
from scipy.special import logsumexp
import numpy as np
from scipy.optimize import minimize
from typing import Dict, List, Optional, Tuple, Union
from collections import defaultdict
from functools import partial

from ..data.data_types import SampleData, LabelMapping
from .likelihood import (
    softmax_transform,
    compute_human_log_likelihood,
    compute_llm_log_likelihood_swap
)
from .particle_filter import (
    systematic_resampling,
    compute_ess,
    mcmc_move_fast,
    weighted_statistics
)
from .diagnostics import DiagnosticsPrinter, generate_learning_report


class StrictBayesianEvaluator:

    def __init__(
        self,
        n_particles: int = 1000,
        lambda_diag: float = 2.0,
        lambda_off: float = 1.0,
        sigma_beta: float = 1.0,
        mu_eta: Optional[np.ndarray] = None,
        Sigma_eta: Optional[np.ndarray] = None,
        ess_threshold_factor: float = 0.5,
        mcmc_step_size: float = 0.5,
        verbose: bool = False,
        max_print_raters: int = 2,
        print_interval: int = 1,
        update_human_params: bool = True,
        update_llm_params: bool = True,
        use_swap_logits_ba: bool = True,
        zero_human_likelihood: bool = False,
        zero_llm_likelihood: bool = False,
        human_priors: Optional[Dict[str, np.ndarray]] = None
    ):
        """        
        Args:
            n_particles: Number of particles M.
            lambda_diag: Diagonal parameter of the Dirichlet prior.
            lambda_off: Off-diagonal parameter of the Dirichlet prior.
            sigma_beta: Prior standard deviation of the LLM position bias beta.
            mu_eta: Prior mean of eta_t, mu_0.
            Sigma_eta: Prior covariance of eta_t, Sigma_0.
            ess_threshold_factor: ESS resampling threshold factor.
            mcmc_step_size: Initial MCMC move step size.
            verbose: Whether to enable detailed diagnostic output.
            max_print_raters: Maximum number of raters to display in a single print.
            print_interval: Print diagnostics every N samples.
            update_human_params: Whether to update the human confusion matrix C_r.
            update_llm_params: Whether to update the LLM bias parameter beta.
            use_swap_logits_ba: Whether to use swapped-order logits_ba for LLM likelihood.
            zero_human_likelihood: Whether to set human log-likelihood to 0 (for ablation).
            zero_llm_likelihood: Whether to set LLM log-likelihood to 0 (for ablation).
            human_priors: Custom prior confusion matrices for human raters {rater_id: 3x3 numpy array}.
        """
        self.update_human_params = update_human_params
        self.update_llm_params = update_llm_params
        self.use_swap_logits_ba = use_swap_logits_ba
        self.zero_human_likelihood = zero_human_likelihood
        self.zero_llm_likelihood = zero_llm_likelihood
        self.human_priors = human_priors if human_priors is not None else {}
        self.M = n_particles
        self.lambda_diag = lambda_diag
        self.lambda_off = lambda_off
        self.sigma_beta = sigma_beta
        self.ess_threshold = n_particles * ess_threshold_factor
        self.epsilon_0 = mcmc_step_size

        self.mu_eta = mu_eta if mu_eta is not None else np.array([0.0, 0.0])
        self.Sigma_eta = Sigma_eta if Sigma_eta is not None else np.eye(2)
        self.inv_Sigma_eta = np.linalg.inv(self.Sigma_eta)

        self.beta_particles: Dict[str, np.ndarray] = {}
        self.weights: Dict[str, np.ndarray] = {}

        self.C_params: Dict[str, np.ndarray] = {}

        self.t = 0

        self.beta_history: Dict[str, List] = defaultdict(list)
        self.ess_history: Dict[str, List] = defaultdict(list)
        self.pi_history: List[np.ndarray] = []
        self.variance_history: Dict[str, List] = defaultdict(list)

        self._current_eta: Optional[np.ndarray] = None

        self.diagnostics = DiagnosticsPrinter(max_print_raters, print_interval,
                                              lambda_diag=lambda_diag, lambda_off=lambda_off)
        self.verbose = verbose

    def _init_llm_particles(self, llm_id: str):
        """        
        Initialization (t=0): beta_{j,0}^{(m)} ~ i.i.d. N(0, sigma_beta^2), w_{j,0}^{(m)} = 1/M.
        """
        if llm_id not in self.beta_particles:
            self.beta_particles[llm_id] = np.random.normal(
                0, self.sigma_beta, self.M
            )
            self.weights[llm_id] = np.ones(self.M) / self.M

    def _init_rater_params(self, rater_id: str):
        """
        Initialize Dirichlet parameters for a rater (prior distribution).
        """
        if rater_id not in self.C_params:
            if rater_id in self.human_priors:
                self.C_params[rater_id] = self.human_priors[rater_id].copy()
            else:
                alpha_mat = np.full((3, 3), self.lambda_off)
                np.fill_diagonal(alpha_mat, self.lambda_diag)
                self.C_params[rater_id] = alpha_mat

    def _get_prior_C_estimate(self, rater_id: str) -> np.ndarray:
        """Return the prior C_r estimate for a rater."""
        if rater_id in self.human_priors:
            alpha_mat = self.human_priors[rater_id].copy()
        else:
            alpha_mat = np.full((3, 3), self.lambda_off)
            np.fill_diagonal(alpha_mat, self.lambda_diag)
        row_sums = alpha_mat.sum(axis=1, keepdims=True)
        return alpha_mat / row_sums

    def _get_C_estimates(self, human_judgments: Optional[Dict[str, str]] = None) -> Dict[str, np.ndarray]:
        """
        Return the posterior mean estimates of C_r.
        
        Dirichlet posterior mean: E[C_r[k,l]] = alpha_{r,k,l} / sum_{l'} alpha_{r,k,l'}.
        """
        C_estimates = {}

        for rater_id, alpha_mat in self.C_params.items():
            row_sums = alpha_mat.sum(axis=1, keepdims=True)
            C_estimates[rater_id] = alpha_mat / row_sums

        if human_judgments is not None:
            for rater_id in human_judgments.keys():
                if rater_id not in C_estimates:
                    C_estimates[rater_id] = self._get_prior_C_estimate(rater_id)

        return C_estimates

    def _local_map_estimate(
        self,
        human_judgments: Dict[str, str],
        llm_judgments: Dict[str, Tuple[str, str]],
        beta_fixed: Union[float, Dict[str, float]],
        C_estimates: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """        
        Args:
            beta_fixed: A single float (backward compatibility) or Dict[str, float] (per-LLM independent beta).
        """
        def neg_log_posterior(eta):
            diff = eta - self.mu_eta
            log_prior = -0.5 * (diff @ self.inv_Sigma_eta @ diff)


            if self.zero_human_likelihood:
                log_lik_human = 0.0
            else:
                log_lik_human = compute_human_log_likelihood(eta, human_judgments, C_estimates)
            
            if self.zero_llm_likelihood:
                log_lik_llm = 0.0
            else:
                if isinstance(beta_fixed, dict):
                    log_lik_llm = 0.0
                    for lid, (y_ab, y_ba) in llm_judgments.items():
                        if lid in beta_fixed:
                            log_lik_llm += compute_llm_log_likelihood_swap(
                                eta, beta_fixed[lid], {lid: (y_ab, y_ba)},
                                use_swap_logits_ba=self.use_swap_logits_ba
                            )
                else:
                    log_lik_llm = compute_llm_log_likelihood_swap(
                        eta, beta_fixed, llm_judgments,
                        use_swap_logits_ba=self.use_swap_logits_ba
                    )
            
            return -(log_prior + log_lik_human + log_lik_llm)

        result = minimize(neg_log_posterior, self.mu_eta, method='L-BFGS-B')
        return result.x

    def _update_C_params(self, human_judgments: Dict[str, str], pi_current: np.ndarray):
        """
        Online cumulative update of the human confusion matrix C_r.
        """
        
        for rater_id, label in human_judgments.items():
            self._init_rater_params(rater_id)
            observed_k = LabelMapping.to_index(label)

            k_star = np.argmax(pi_current)
            self.C_params[rater_id][k_star, observed_k] += 1



    def update_online(self, sample: SampleData):
        self.t += 1
        human_judgments = sample.human_judgments
        llm_judgments = sample.llm_judgments

        for llm_id in llm_judgments.keys():
            self._init_llm_particles(llm_id)

        C_estimates = self._get_C_estimates(human_judgments)

        # ===== 论文第4.3.1节：逐粒子独立局部推断 =====
        # 删除原 avg_beta 跨 LLM 平均逻辑
        eta_particles = np.zeros((self.M, 2))

        if llm_judgments:
            for m in range(self.M):
                # 为粒子 m 收集所有 LLM 的 beta_j^{(m)}
                beta_dict_m = {
                    lid: self.beta_particles[lid][m]
                    for lid in llm_judgments.keys()
                }
                eta_particles[m] = self._local_map_estimate(
                    human_judgments, llm_judgments, beta_dict_m, C_estimates
                )
        else:
            # 无 LLM 时退化为单点 MAP
            eta_map = self._local_map_estimate(human_judgments, {}, 0.0, C_estimates)
            eta_particles[:] = eta_map

        # 用粒子平均 pi 作为当前样本代表（用于 C_r 更新与诊断）
        pi_particles = np.array([softmax_transform(eta) for eta in eta_particles])
        pi_current = np.mean(pi_particles, axis=0)
        self._current_eta = eta_particles[0]  # 保留一个代表性值
        self.pi_history.append(pi_current)
        
        all_llm_ids = list(llm_judgments.keys())
        llm_idx_map = {lid: i for i, lid in enumerate(all_llm_ids)}

        # ===== 论文第4.3.2-4.3.4节：逐 LLM 粒子滤波 =====
        if self.update_llm_params:
            for llm_id in llm_judgments.keys():
                if llm_id not in self.beta_particles:
                    continue

                particles = self.beta_particles[llm_id]
                weights = self.weights[llm_id]

                log_weights = np.log(weights + 1e-300)

                for m in range(self.M):
                    beta_m = particles[m]
                    eta_m = eta_particles[m]  # 使用粒子 m 独立的 eta_t^{(m)}
                    
                    log_lik_human = compute_human_log_likelihood(eta_m, human_judgments, C_estimates)
                    # log_lik_human = 0.0
                    log_lik_llm = compute_llm_log_likelihood_swap(
                        eta_m, beta_m, {llm_id: llm_judgments[llm_id]},
                        use_swap_logits_ba=self.use_swap_logits_ba
                    )
                    log_lik_total = log_lik_human + log_lik_llm
                    log_weights[m] += log_lik_total

                max_log_w = np.max(log_weights)
                weights = np.exp(log_weights - max_log_w)
                weights = weights / np.sum(weights)
                self.weights[llm_id] = weights

                ess = compute_ess(weights)
                self.ess_history[llm_id].append(ess)

                if ess < self.ess_threshold:
                    indices = systematic_resampling(weights)
                    particles = particles[indices]
                    weights = np.ones(self.M) / self.M
                    self.beta_particles[llm_id] = particles
                    self.weights[llm_id] = weights

                # MCMC 移动使用 eta 粒子均值作为代表性 eta
                eta_mean = np.mean(eta_particles, axis=0)
                epsilon = self.epsilon_0 / np.sqrt(self.t)
                new_particles = mcmc_move_fast(
                    particles, weights, eta_mean,
                    human_judgments, llm_judgments, llm_id,
                    self.sigma_beta, epsilon,
                    partial(
                        compute_llm_log_likelihood_swap,
                        use_swap_logits_ba=self.use_swap_logits_ba
                    ),
                    lambda eta, hj: compute_human_log_likelihood(eta, hj, C_estimates)
                )

                # new_particles = mcmc_move_slow(
                #     particles, weights, 
                #     eta_mean,  # 或 eta_particles[m] 如果逐粒子不同
                #     human_judgments, llm_judgments, llm_id,
                #     self.sigma_beta, epsilon,
                #     compute_llm_log_likelihood_swap,
                #     lambda eta, hj: compute_human_log_likelihood(eta, hj, C_estimates),
                #     # ===== 新增参数 =====
                #     mu_eta=self.mu_eta,
                #     inv_Sigma_eta=self.inv_Sigma_eta,
                #     all_llm_ids=all_llm_ids,
                #     beta_particles_dict=self.beta_particles,
                #     llm_idx_in_dict=llm_idx_map[llm_id],
                #     max_refine_steps=2,  # 快速refine 2步，平衡速度与精度
                #     refine_lr=0.05,
                # )
                self.beta_particles[llm_id] = new_particles

                mean_beta = np.average(new_particles, weights=self.weights[llm_id])
                self.beta_history[llm_id].append(mean_beta)

            for llm_id in llm_judgments.keys():
                if llm_id in self.beta_particles:
                    particles = self.beta_particles[llm_id]
                    weights = self.weights[llm_id]
                    mean_beta = np.average(particles, weights=weights)
                    variance = np.average((particles - mean_beta) ** 2, weights=weights)
                    self.variance_history[llm_id].append(variance)

        if self.update_human_params:
            self._update_C_params(human_judgments, pi_current)

        if self.verbose:
            self.diagnostics.print_sample_report(
                self.t, sample, self.C_params,
                self.beta_particles, self.weights,
                self._current_eta, self.M,
                self.get_llm_posterior_stats
            )


    def get_llm_posterior_stats(self, llm_id: str) -> Dict:
        """
        获取LLM位置偏差的后验统计（论文第5.1节）
        
        Returns:
            {
                'mean': 后验均值,
                'variance': 后验方差,
                'ci_95': 95%可信区间,
                'ess': 有效样本量,
                'converged': 是否收敛
            }
        """
        if llm_id not in self.beta_particles:
            return {}

        particles = self.beta_particles[llm_id]
        weights = self.weights[llm_id]

        return weighted_statistics(particles, weights)

    def infer_with_fixed_params(
        self,
        human_judgments: Dict[str, str],
        llm_judgments: Dict[str, Tuple[str, str]]
    ) -> Dict:
        C_estimates = {}
        for rater_id in human_judgments.keys():
            if rater_id in self.C_params:
                alpha_mat = self.C_params[rater_id]
                C_estimates[rater_id] = alpha_mat / alpha_mat.sum(axis=1, keepdims=True)
            else:
                C_estimates[rater_id] = self._get_prior_C_estimate(rater_id)
        
        # ===== 修复：各 LLM 独立后验均值，不跨 LLM 平均 =====
        beta_dict = {}
        if llm_judgments and self.beta_particles:
            for lid in llm_judgments.keys():
                if lid in self.beta_particles:
                    beta_dict[lid] = np.average(
                        self.beta_particles[lid], weights=self.weights[lid]
                    )
                else:
                    beta_dict[lid] = 0.0
        
        # 传入各 LLM 独立 beta 求解 eta（_local_map_estimate 已支持 Dict）
        eta = self._local_map_estimate(human_judgments, llm_judgments, beta_dict, C_estimates)
        pi = softmax_transform(eta)
        winner_idx = int(np.argmax(pi))
        winner = LabelMapping.from_index(winner_idx)
        confidence = float(pi[winner_idx])
        entropy = -np.sum(pi * np.log(pi + 1e-10))
        
        log_lik, human_log_lik, llm_log_lik = self._compute_predictive_log_likelihood(
            human_judgments=human_judgments, llm_judgments=llm_judgments, C_estimates=C_estimates
        )
        
        return {
            'pi_est': pi.tolist(),
            'eta': eta.tolist(),
            'winner': winner,
            'confidence': confidence,
            'entropy': float(entropy),
            'decision_advice': self._generate_advice(pi, winner, confidence),
            'predictive_log_likelihood': log_lik,
            'human_log_likelihood': human_log_lik,
            'llm_log_likelihood': llm_log_lik
        }
    

    def _compute_predictive_log_likelihood(
        self,
        human_judgments: Dict[str, str],
        llm_judgments: Dict[str, Tuple[str, str]],
        C_estimates: Dict[str, np.ndarray],
        n_samples: int = 1000
    ) -> float:
        # pdb.set_trace() 
        
        if n_samples <= 0:
            return 0.0
            
        # 1. 采样（保持不变）
        eta_samples = np.random.multivariate_normal(
            self.mu_eta, self.Sigma_eta, n_samples
        )
        
        llm_ids = list(llm_judgments.keys()) if llm_judgments else []
        beta_samples_dict = {}
        
        if llm_ids and self.beta_particles:
            for llm_id in llm_ids:
                if llm_id in self.beta_particles:
                    particles = self.beta_particles[llm_id]
                    weights = self.weights[llm_id]
                    weights_norm = weights / np.sum(weights)
                    indices = np.random.choice(len(particles), size=n_samples, p=weights_norm)
                    beta_samples_dict[llm_id] = particles[indices]
                else:
                    beta_samples_dict[llm_id] = np.zeros(n_samples)
        
        # 2. 收集对数似然
        log_likelihoods = []  # 存储 log P(y|eta_i, beta_i)
        llm_log_like = []
        huamn_log_like = []
        
        for i in range(n_samples):
            eta = eta_samples[i]
            
            # 计算对数似然（保持不变）
            if self.zero_human_likelihood:
                log_prob_human = 0.0
            else:
                log_prob_human = compute_human_log_likelihood(
                    eta, human_judgments, C_estimates
                )
            
            log_prob_llm = 0.0
            if not self.zero_llm_likelihood and llm_ids:
                for llm_id in llm_ids:
                    if llm_id in beta_samples_dict:
                        beta_i = beta_samples_dict[llm_id][i]
                        log_prob_llm += compute_llm_log_likelihood_swap(
                            eta, beta_i, {llm_id: llm_judgments[llm_id]},
                            use_swap_logits_ba=self.use_swap_logits_ba
                        )
            
            total_log_prob = log_prob_human + log_prob_llm
            log_likelihoods.append(total_log_prob)
            huamn_log_like.append(log_prob_human)
            llm_log_like.append(log_prob_llm)

        # 3. 数值稳定的计算：log(mean(exp(x))) = logsumexp(x) - log(N)
        # 使用 scipy.special.logsumexp
        log_marginal_likelihood = logsumexp(log_likelihoods) - np.log(n_samples)
        human_log_marginal = logsumexp(huamn_log_like) - np.log(n_samples)
        llm_log_marginal = logsumexp(llm_log_like) - np.log(n_samples)

        return float(log_marginal_likelihood), float(human_log_marginal), float(llm_log_marginal)

    def _generate_advice(self, pi: np.ndarray, winner: str, confidence: float) -> str:
        """生成决策建议文本"""
        if confidence > 0.6:
            return f"高置信判定：'{winner}更好'"
        elif pi[1] > 0.4:  # 平局概率高
            return "不确定/平局，建议人工复审"
        elif np.std(pi) > 0.15:
            return "证据冲突，需增加标注"
        else:
            return f"倾向判定：'{winner}更好'（置信度{confidence:.2f}）"
    
    def get_sample_verdict(self, eta: Optional[np.ndarray] = None) -> Dict:
        """
        获取当前样本级的裁决估计（论文第6.1节）
        
        Returns:
            {
                'pi_est': [π_A, π_T, π_B] 点估计,
                'winner': 'A'/'T'/'B',
                'confidence': 最大概率值,
                'entropy': 后验熵,
                'decision_advice': 决策建议
            }
        """
        if eta is None:
            eta = self._current_eta if self._current_eta is not None else np.array([0, 0])

        pi = softmax_transform(eta)
        winner_idx = int(np.argmax(pi))
        winner = LabelMapping.from_index(winner_idx)
        confidence = float(pi[winner_idx])
        entropy = -np.sum(pi * np.log(pi + 1e-10))

        if confidence > 0.6:
            advice = f"高置信判定：'{winner}更好'"
        elif pi[1] > 0.4:
            advice = "不确定/平局，建议人工复审"
        elif np.std(pi) > 0.15:
            advice = "证据冲突，需增加标注"
        else:
            advice = f"倾向判定：'{winner}更好'（置信度{confidence:.2f}）"

        return {
            'pi_est': pi.tolist(),
            'eta': eta.tolist(),
            'winner': winner,
            'confidence': confidence,
            'entropy': float(entropy),
            'decision_advice': advice
        }

    def get_model_win_rate(self) -> Dict:
        """
        模型级比较：累积至T的期望胜率（论文第6.2节）
        """
        if not self.pi_history:
            return {}

        T = len(self.pi_history)
        pi_array = np.array(self.pi_history)

        return {
            'win_rate_A': float(np.mean(pi_array[:, 0])),
            'win_rate_B': float(np.mean(pi_array[:, 2])),
            'tie_rate': float(np.mean(pi_array[:, 1])),
            'total_samples': T
        }

    def generate_learning_report(self) -> str:
        """生成累积学习报告（论文第6.3节）"""
        return generate_learning_report(
            self.beta_particles,
            self.weights,
            self.beta_history,
            self.pi_history,
            self.M,
            self.get_llm_posterior_stats
        )
