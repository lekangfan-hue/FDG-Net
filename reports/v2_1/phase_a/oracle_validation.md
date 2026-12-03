# Phase A / D — Combined Oracle Validation Summary

All V1/V2/V2.1 Oracle mechanisms pass exact likelihood, Bayesian posterior, variance/moment matching, and MC convergence checks (`tests/v2/` + `tests/v2_1/`).

## Higher-Order Trajectory Oracle Diagnostics (Phase D & D2)
```json
{
  "heavy_tail": {
    "student_t": {
      "variant": "student_t",
      "per_state": {
        "state_0": {
          "marginal_mean": 0.008083755150437355,
          "marginal_var": 1.0196940898895264,
          "innov_var": 1.0270977020263672,
          "lag1_autocorr": 0.4950578101776464,
          "sq_innov_lag1_autocorr": 0.004263817219729581,
          "innov_skewness": -0.6429020291864171,
          "innov_excess_kurtosis": 18.77282507024717,
          "innov_abs_q95": 1.9951722562313057,
          "innov_abs_q99": 3.2052106046676654,
          "innov_exceed_2.5": 0.024936170212765958,
          "extreme_burst_mean_duration": 1.109471820596046
        },
        "state_1": {
          "marginal_mean": 0.0024475010577589273,
          "marginal_var": 1.001955509185791,
          "innov_var": 1.0038954019546509,
          "lag1_autocorr": 0.4986872640925495,
          "sq_innov_lag1_autocorr": 0.006824655985800916,
          "innov_skewness": -0.038351658854840945,
          "innov_excess_kurtosis": 1.7685249844058761,
          "innov_abs_q95": 2.007070648670196,
          "innov_abs_q99": 2.929800925254824,
          "innov_exceed_2.5": 0.02073758865248227,
          "extreme_burst_mean_duration": 1.1379494007989348
        },
        "state_2": {
          "marginal_mean": 0.007222723215818405,
          "marginal_var": 0.9891757965087891,
          "innov_var": 0.9911132454872131,
          "lag1_autocorr": 0.49971322932023926,
          "sq_innov_lag1_autocorr": -0.0030678674792435105,
          "innov_skewness": -0.008875296012765837,
          "innov_excess_kurtosis": 0.26356447722136833,
          "innov_abs_q95": 1.9645650386810303,
          "innov_abs_q99": 2.643107857704165,
          "innov_exceed_2.5": 0.01446808510638298,
          "extreme_burst_mean_duration": 1.1334318069916298
        }
      },
      "posterior_diagnostics": {
        "accuracy": 0.7333333333333333,
        "nll": 0.5595498857775896,
        "brier_score": 0.34781303497918287,
        "entropy": 0.5875146803653811,
        "normalized_entropy": 0.534778908287698,
        "confusion_matrix": [
          [
            122,
            27,
            1
          ],
          [
            24,
            91,
            35
          ],
          [
            2,
            31,
            117
          ]
        ],
        "per_state_accuracy": {
          "state_0": 0.8133333333333334,
          "state_1": 0.6066666666666667,
          "state_2": 0.78
        },
        "n_samples": 450
      }
    },
    "garch_clustering": {
      "variant": "garch_clustering",
      "per_state": {
        "state_0": {
          "marginal_mean": -0.013533501885831356,
          "marginal_var": 0.9913725256919861,
          "innov_var": 1.0061461925506592,
          "lag1_autocorr": 0.488940383123256,
          "sq_innov_lag1_autocorr": 0.013828934181129671,
          "innov_skewness": 0.008090654918464222,
          "innov_excess_kurtosis": 0.05862281523745061,
          "innov_abs_q95": 1.9716819226741784,
          "innov_abs_q99": 2.5990369796752986,
          "innov_exceed_2.5": 0.012851063829787235,
          "extreme_burst_mean_duration": 1.1585634009284143
        },
        "state_1": {
          "marginal_mean": -0.012639371678233147,
          "marginal_var": 1.0247070789337158,
          "innov_var": 1.0248178243637085,
          "lag1_autocorr": 0.5014389087025503,
          "sq_innov_lag1_autocorr": 0.1954930534852762,
          "innov_skewness": 0.04994261577109605,
          "innov_excess_kurtosis": 0.5698041994703895,
          "innov_abs_q95": 2.0120884776115413,
          "innov_abs_q99": 2.7810309863090543,
          "innov_exceed_2.5": 0.017446808510638297,
          "extreme_burst_mean_duration": 1.2827948080640708
        },
        "state_2": {
          "marginal_mean": 0.007596932351589203,
          "marginal_var": 0.9748814105987549,
          "innov_var": 0.9706242084503174,
          "lag1_autocorr": 0.4992724839628373,
          "sq_innov_lag1_autocorr": 0.4019995650050586,
          "innov_skewness": -0.3465555254837805,
          "innov_excess_kurtosis": 11.598903520189637,
          "innov_abs_q95": 1.9089235842227903,
          "innov_abs_q99": 3.184385249614717,
          "innov_exceed_2.5": 0.02195744680851064,
          "extreme_burst_mean_duration": 1.4527385159010602
        }
      },
      "posterior_diagnostics": {
        "accuracy": 0.92,
        "nll": 0.21103215195554278,
        "brier_score": 0.1210451680405226,
        "entropy": 0.18641087549563168,
        "normalized_entropy": 0.16967849114597544,
        "confusion_matrix": [
          [
            141,
            9,
            0
          ],
          [
            15,
            125,
            10
          ],
          [
            0,
            2,
            148
          ]
        ],
        "per_state_accuracy": {
          "state_0": 0.94,
          "state_1": 0.8333333333333334,
          "state_2": 0.9866666666666667
        },
        "n_samples": 450
      }
    }
  },
  "multimodal": {
    "moment_matched_bimodal": {
      "variant": "moment_matched_bimodal",
      "n_mc": 6000,
      "per_state": {
        "state_0": {
          "gamma": 0.0,
          "max_abs_mean": 0.036460162377048015,
          "cov_frobenius_err_vs_sigma": 0.0603999450387299,
          "mode_proj_bimodality_coeff": 0.3354137165814865,
          "early_late_trajectory_coherence": 0.4005232551261107,
          "early_late_sign_agreement": 0.6325
        },
        "state_1": {
          "gamma": 0.72,
          "max_abs_mean": 0.025801498607005972,
          "cov_frobenius_err_vs_sigma": 0.06128065429839548,
          "mode_proj_bimodality_coeff": 0.4092802877088479,
          "early_late_trajectory_coherence": 0.41451121778987626,
          "early_late_sign_agreement": 0.6725
        },
        "state_2": {
          "gamma": 0.94,
          "max_abs_mean": 0.032347131791689514,
          "cov_frobenius_err_vs_sigma": 0.05411683532884682,
          "mode_proj_bimodality_coeff": 0.6919963860241242,
          "early_late_trajectory_coherence": 0.37420525701095264,
          "early_late_sign_agreement": 0.7891666666666667
        }
      },
      "rel_cov_diff_s0_vs_s2": 0.08243589587200982
    },
    "three_mode_mixture": {
      "variant": "three_mode_mixture",
      "n_mc": 6000,
      "per_state": {
        "state_0": {
          "gamma": 0.0,
          "max_abs_mean": 0.28268664411394884,
          "cov_frobenius_err_vs_sigma": 0.5951119226098054,
          "mode_proj_bimodality_coeff": 1.0766941078543473,
          "early_late_trajectory_coherence": 0.601739571972964,
          "early_late_sign_agreement": 0.824
        },
        "state_1": {
          "gamma": 0.72,
          "max_abs_mean": 0.28013446298353667,
          "cov_frobenius_err_vs_sigma": 0.5904102281297835,
          "mode_proj_bimodality_coeff": 0.8692753521295623,
          "early_late_trajectory_coherence": 0.648736363160651,
          "early_late_sign_agreement": 0.8206666666666667
        },
        "state_2": {
          "gamma": 0.94,
          "max_abs_mean": 0.2608872904677216,
          "cov_frobenius_err_vs_sigma": 0.5646540757586421,
          "mode_proj_bimodality_coeff": 0.42941859496292045,
          "early_late_trajectory_coherence": 0.7075237338634829,
          "early_late_sign_agreement": 0.7861666666666667
        }
      },
      "rel_cov_diff_s0_vs_s2": 0.21745186325242472
    }
  }
}
```
