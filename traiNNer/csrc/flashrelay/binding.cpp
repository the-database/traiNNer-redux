#include <torch/extension.h>
#include <tuple>
#include <vector>

namespace fr_train {

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ln128_gain_fwd(
    const torch::Tensor& x, const torch::Tensor& w_raw, const torch::Tensor& b, double w_gain, double eps);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ln128_gain_bwd(
    const torch::Tensor& dy, const torch::Tensor& x, const torch::Tensor& mean,
    const torch::Tensor& rstd, const torch::Tensor& w_raw, double w_gain);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> res_ln128_gain_fwd(
    const torch::Tensor& x, const torch::Tensor& delta, const torch::Tensor& w_raw,
    const torch::Tensor& b, double w_gain, double eps);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> res_ln128_gain_bwd(
    const torch::Tensor& dz_skip, const torch::Tensor& dy, const torch::Tensor& z_saved,
    const torch::Tensor& mean, const torch::Tensor& rstd, const torch::Tensor& w_raw, double w_gain);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> gelu_split_ln128_fwd(
    const torch::Tensor& fc1, const torch::Tensor& w_raw, const torch::Tensor& b, double w_gain, double eps);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> gelu_split_ln128_bwd(
    const torch::Tensor& da, const torch::Tensor& dgn, const torch::Tensor& fc1,
    const torch::Tensor& mean, const torch::Tensor& rstd, const torch::Tensor& w_raw, double w_gain);

torch::Tensor dw3x3_mul_nhwc_fwd(
    const torch::Tensor& gn, const torch::Tensor& a, const torch::Tensor& weight,
    const torch::Tensor& bias, double dw_gain);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> dw3x3_mul_nhwc_bwd(
    const torch::Tensor& dout, const torch::Tensor& gn, const torch::Tensor& a,
    const torch::Tensor& weight, const torch::Tensor& bias, double dw_gain);

torch::Tensor qkvg_wn_fwd(
    const torch::Tensor& w_raw, const torch::Tensor& wn_gain, double wn_scale, int64_t out_dtype_code);
std::tuple<torch::Tensor, torch::Tensor> qkvg_wn_bwd(
    const torch::Tensor& dw_eff, const torch::Tensor& w_raw, const torch::Tensor& wn_gain, double wn_scale);
torch::Tensor bias_sum_bwd(const torch::Tensor& dy);
std::tuple<torch::Tensor, torch::Tensor> linear_bwd_dw_db(
    const torch::Tensor& dy, const torch::Tensor& x, bool out_fp32);
torch::Tensor signed_permute128_fwd(
    const torch::Tensor& x, const torch::Tensor& perm_idx, const torch::Tensor& perm_sgn);
torch::Tensor signed_permute128_bwd(
    const torch::Tensor& dy, const torch::Tensor& inv_perm_idx, const torch::Tensor& perm_sgn);
torch::Tensor iet_qk_to_masses(
    const torch::Tensor& q_iet, const torch::Tensor& k_iet, double scale);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> center_kv_fwd(const torch::Tensor& k, const torch::Tensor& v);
std::tuple<torch::Tensor, torch::Tensor> center_kv_bwd(
    const torch::Tensor& dk, const torch::Tensor& dv, const torch::Tensor& dv_mean);
torch::Tensor add_token_mean_fwd(const torch::Tensor& x, const torch::Tensor& mean);
torch::Tensor add_token_mean_bwd(const torch::Tensor& dy);
torch::Tensor pos_bound_gain_fwd(const torch::Tensor& g, double lo, double span, double inv_slope, double bias);
torch::Tensor pos_bound_gain_bwd(
    const torch::Tensor& dy, const torch::Tensor& g, double span, double inv_slope, double bias);
std::tuple<torch::Tensor, torch::Tensor> w8_flash_fwd(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v, double scale);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> w8_flash_bwd(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& o, const torch::Tensor& do_t, const torch::Tensor& lse, double scale);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
bifocal_pack_std_fwd(
    const torch::Tensor& qkvg, const torch::Tensor& pq_n, const torch::Tensor& pk_n,
    const torch::Tensor& pq_f, const torch::Tensor& pk_f,
    int64_t n_near, int64_t near_shift, int64_t far_shift, bool qk_norm,
    const c10::optional<torch::Tensor>& q_gain);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
bifocal_pack_std_bwd(
    const torch::Tensor& dq_n, const torch::Tensor& dk_n, const torch::Tensor& dv_n,
    const torch::Tensor& dq_f, const torch::Tensor& dk_f, const torch::Tensor& dv_f,
    const torch::Tensor& dgate,
    int64_t B, int64_t H, int64_t W, int64_t n_near, int64_t near_shift, int64_t far_shift,
    const torch::Tensor& qkvg, bool qk_norm, const c10::optional<torch::Tensor>& q_gain);

std::vector<torch::Tensor> bifocal_pack_w32compact_fwd(
    const torch::Tensor& qkvg, const torch::Tensor& pq_n, const torch::Tensor& pk_n,
    const torch::Tensor& pq_f, const torch::Tensor& pk_f,
    int64_t n_near, int64_t near_shift, bool qk_norm, const c10::optional<torch::Tensor>& q_gain);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
bifocal_pack_w32compact_bwd(
    const torch::Tensor& dq_n, const torch::Tensor& dk_n, const torch::Tensor& dv_n,
    const torch::Tensor& dq_c, const torch::Tensor& dk_c, const torch::Tensor& dv_c,
    const torch::Tensor& dq_e, const torch::Tensor& dk_e, const torch::Tensor& dv_e,
    const torch::Tensor& dq_i, const torch::Tensor& dk_i, const torch::Tensor& dv_i,
    const torch::Tensor& dgate,
    int64_t B, int64_t H, int64_t W, int64_t n_near, int64_t near_shift,
    const torch::Tensor& qkvg, bool qk_norm, const c10::optional<torch::Tensor>& q_gain);
torch::Tensor qk_bound_norm_fwd(const torch::Tensor& qkvg);
torch::Tensor qk_bound_norm_bwd(const torch::Tensor& dy, const torch::Tensor& qkvg);
torch::Tensor qk_bound_norm_gain_fwd(const torch::Tensor& qkvg, const torch::Tensor& p);
std::tuple<torch::Tensor, torch::Tensor> qk_bound_norm_gain_bwd(
    const torch::Tensor& dy, const torch::Tensor& qkvg, const torch::Tensor& p);
torch::Tensor rms_cond_fwd(const torch::Tensor& x, int64_t cdim);
torch::Tensor rms_cond_bwd(const torch::Tensor& dy, const torch::Tensor& x, int64_t cdim);

torch::Tensor bifocal_unpack_gate_std_fwd(
    const torch::Tensor& o_near, const torch::Tensor& o_far, const torch::Tensor& gate,
    int64_t n_near, int64_t near_shift, int64_t far_shift);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> bifocal_unpack_gate_std_bwd(
    const torch::Tensor& dgated, const torch::Tensor& o_near, const torch::Tensor& o_far, const torch::Tensor& gate,
    int64_t n_near, int64_t near_shift, int64_t far_shift);

torch::Tensor bifocal_unpack_gate_w32compact_fwd(
    const torch::Tensor& o_near,
    const torch::Tensor& o_c, const torch::Tensor& o_e, const torch::Tensor& o_i,
    const torch::Tensor& gate, int64_t n_near, int64_t near_shift);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
bifocal_unpack_gate_w32compact_bwd(
    const torch::Tensor& dgated, const torch::Tensor& o_near,
    const torch::Tensor& o_c, const torch::Tensor& o_e, const torch::Tensor& o_i,
    const torch::Tensor& gate, int64_t n_near, int64_t near_shift);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
iet_pack_rot_fwd(
    const torch::Tensor& qkvg, const torch::Tensor& tile_ids,
    const torch::Tensor& pq_n, const torch::Tensor& pk_n,
    const torch::Tensor& pq_loc, const torch::Tensor& pk_loc,
    const torch::Tensor& cy, const torch::Tensor& sy,
    const torch::Tensor& cx, const torch::Tensor& sx,
    int64_t n_near, int64_t near_shift);
std::vector<torch::Tensor> iet_pack_rot_bwd(
    const torch::Tensor& dq_n, const torch::Tensor& dk_n, const torch::Tensor& dv_n,
    const torch::Tensor& dq_iet, const torch::Tensor& dk_iet, const torch::Tensor& dv_iet,
    const torch::Tensor& dgate, const torch::Tensor& tile_ids,
    const torch::Tensor& pk_loc,
    const torch::Tensor& cy, const torch::Tensor& sy,
    const torch::Tensor& cx, const torch::Tensor& sx,
    int64_t B, int64_t H, int64_t W, int64_t n_near, int64_t near_shift);

torch::Tensor iet_unpack_gate_fwd(
    const torch::Tensor& o_near, const torch::Tensor& o_iet, const torch::Tensor& gate,
    int64_t n_near, int64_t near_shift);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> iet_unpack_gate_bwd(
    const torch::Tensor& dgated, const torch::Tensor& o_near, const torch::Tensor& o_iet, const torch::Tensor& gate,
    int64_t n_near, int64_t near_shift);

torch::Tensor iet_scores_to_masses(const torch::Tensor& scores);
std::tuple<torch::Tensor, torch::Tensor> fourier_factors_rect_fwd(
    const torch::Tensor& coords, const torch::Tensor& freq,
    const torch::Tensor& a_raw, const torch::Tensor& b_raw,
    double amp_gain, double content, double amp_bound);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fourier_factors_rect_bwd(
    const torch::Tensor& dpq, const torch::Tensor& dpk,
    const torch::Tensor& coords, const torch::Tensor& freq,
    const torch::Tensor& a_raw, const torch::Tensor& b_raw,
    double amp_gain, double content, double amp_bound);

bool fused_linear_supported(int64_t k, int64_t n);
torch::Tensor fused_linear_fwd(const torch::Tensor& x, const torch::Tensor& w, const c10::optional<torch::Tensor>& b,
                               const c10::optional<torch::Tensor>& res);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fused_linear_bwd(const torch::Tensor& dy, const torch::Tensor& x,
                                                                         const torch::Tensor& w, bool need_dx, bool need_db);

std::tuple<torch::Tensor, torch::Tensor> win64_attn_fwd(const torch::Tensor& q, const torch::Tensor& k,
                                                        const torch::Tensor& v, double scale);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> win64_attn_bwd(const torch::Tensor& dout, const torch::Tensor& q,
                                                                       const torch::Tensor& k, const torch::Tensor& v,
                                                                       const torch::Tensor& o, const torch::Tensor& lse,
                                                                       double scale);

}  // namespace fr_train

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ln128_gain_fwd", &fr_train::ln128_gain_fwd);
    m.def("ln128_gain_bwd", &fr_train::ln128_gain_bwd);
    m.def("res_ln128_gain_fwd", &fr_train::res_ln128_gain_fwd);
    m.def("res_ln128_gain_bwd", &fr_train::res_ln128_gain_bwd);
    m.def("gelu_split_ln128_fwd", &fr_train::gelu_split_ln128_fwd);
    m.def("gelu_split_ln128_bwd", &fr_train::gelu_split_ln128_bwd);
    m.def("dw3x3_mul_nhwc_fwd", &fr_train::dw3x3_mul_nhwc_fwd);
    m.def("dw3x3_mul_nhwc_bwd", &fr_train::dw3x3_mul_nhwc_bwd);
    m.def("qkvg_wn_fwd", &fr_train::qkvg_wn_fwd);
    m.def("qkvg_wn_bwd", &fr_train::qkvg_wn_bwd);
    m.def("bias_sum_bwd", &fr_train::bias_sum_bwd);
    m.def("linear_bwd_dw_db", &fr_train::linear_bwd_dw_db);
    m.def("signed_permute128_fwd", &fr_train::signed_permute128_fwd);
    m.def("signed_permute128_bwd", &fr_train::signed_permute128_bwd);
    m.def("iet_qk_to_masses", &fr_train::iet_qk_to_masses);
    m.def("center_kv_fwd", &fr_train::center_kv_fwd);
    m.def("center_kv_bwd", &fr_train::center_kv_bwd);
    m.def("add_token_mean_fwd", &fr_train::add_token_mean_fwd);
    m.def("add_token_mean_bwd", &fr_train::add_token_mean_bwd);
    m.def("pos_bound_gain_fwd", &fr_train::pos_bound_gain_fwd);
    m.def("pos_bound_gain_bwd", &fr_train::pos_bound_gain_bwd);
    m.def("w8_flash_fwd", &fr_train::w8_flash_fwd);
    m.def("w8_flash_bwd", &fr_train::w8_flash_bwd);
    m.def("bifocal_pack_std_fwd", &fr_train::bifocal_pack_std_fwd);
    m.def("bifocal_pack_std_bwd", &fr_train::bifocal_pack_std_bwd);
    m.def("bifocal_pack_w32compact_fwd", &fr_train::bifocal_pack_w32compact_fwd);
    m.def("bifocal_pack_w32compact_bwd", &fr_train::bifocal_pack_w32compact_bwd);
    m.def("qk_bound_norm_fwd", &fr_train::qk_bound_norm_fwd);
    m.def("qk_bound_norm_bwd", &fr_train::qk_bound_norm_bwd);
    m.def("qk_bound_norm_gain_fwd", &fr_train::qk_bound_norm_gain_fwd);
    m.def("qk_bound_norm_gain_bwd", &fr_train::qk_bound_norm_gain_bwd);
    m.def("rms_cond_fwd", &fr_train::rms_cond_fwd);
    m.def("rms_cond_bwd", &fr_train::rms_cond_bwd);
    m.def("bifocal_unpack_gate_std_fwd", &fr_train::bifocal_unpack_gate_std_fwd);
    m.def("bifocal_unpack_gate_std_bwd", &fr_train::bifocal_unpack_gate_std_bwd);
    m.def("bifocal_unpack_gate_w32compact_fwd", &fr_train::bifocal_unpack_gate_w32compact_fwd);
    m.def("bifocal_unpack_gate_w32compact_bwd", &fr_train::bifocal_unpack_gate_w32compact_bwd);
    m.def("iet_pack_rot_fwd", &fr_train::iet_pack_rot_fwd);
    m.def("iet_pack_rot_bwd", &fr_train::iet_pack_rot_bwd);
    m.def("iet_unpack_gate_fwd", &fr_train::iet_unpack_gate_fwd);
    m.def("iet_unpack_gate_bwd", &fr_train::iet_unpack_gate_bwd);
    m.def("iet_scores_to_masses", &fr_train::iet_scores_to_masses);
    m.def("fourier_factors_rect_fwd", &fr_train::fourier_factors_rect_fwd);
    m.def("fourier_factors_rect_bwd", &fr_train::fourier_factors_rect_bwd);
    m.def("fused_linear_supported", &fr_train::fused_linear_supported);
    m.def("fused_linear_fwd", &fr_train::fused_linear_fwd);
    m.def("fused_linear_bwd", &fr_train::fused_linear_bwd);
    m.def("win64_attn_fwd", &fr_train::win64_attn_fwd);
    m.def("win64_attn_bwd", &fr_train::win64_attn_bwd);
}
