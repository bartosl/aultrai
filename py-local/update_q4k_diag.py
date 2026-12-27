#!/usr/bin/env python3
"""Update q4k runtime diag to log M>1 (prefill) and trunk HcHeadMix (ohc_*), not blk.40 MTP M=1."""
import pathlib

ROOT = pathlib.Path(".")

def replace_once(rel: str, old: str, new: str) -> None:
    p = ROOT / rel
    txt = p.read_text(encoding="utf-8")
    n = txt.count(old)
    if n != 1:
        raise RuntimeError(f"{rel}: expected 1 match, got {n}")
    p.write_text(txt.replace(old, new, 1), encoding="utf-8")
    print(f"UPDATED: {rel}")

# 1) HC: first 4 M>1 (prefill) + trunk head (ohc_dn_q_/ohc_up_q_)
replace_once(
    "src/model/qwen4hnl_pipes_hc.cpp",
    """        static int hc_log_n = 0;
        if (hc_log_n < 8 && (k == q4h::Q4hHcKernel::DownAct || k == q4h::Q4hHcKernel::UpMix)) {
            hc_log_n++;
            logi("[q4k-diag-hc] k=%d M=%u wq_off=%u ws_off=%u fmt=%u flags=%u dbg=%d eng_ok=%d pre=%d",
                 (int)k, d.pc.M, d.pc.wq_off, d.pc.ws_off, d.pc.fmt, d.pc.flags,
                 (int)q4h_dbg_on_, (int)(g_q4h_moe_shared_eng == this), (int)(g_p_q4h_dense_gemm_pre != VK_NULL_HANDLE));
        }""",
    """        static int hc_pre_n = 0, hc_ohc_n = 0;
        const bool is_ohc = (k == q4h::Q4hHcKernel::DownAct && (uint32_t)(ohc_dn_q_ / 16ull) == d.pc.wq_off) ||
                            (k == q4h::Q4hHcKernel::UpMix   && (uint32_t)(ohc_up_q_ / 16ull) == d.pc.wq_off);
        if ((d.pc.M > 1u && hc_pre_n < 4 && (k == q4h::Q4hHcKernel::DownAct || k == q4h::Q4hHcKernel::UpMix)) ||
            (is_ohc && hc_ohc_n < 4)) {
            if (d.pc.M > 1u) hc_pre_n++;
            else hc_ohc_n++;
            logi("[q4k-diag-hc] %s k=%d M=%u wq_off=%u ws_off=%u fmt=%u flags=%u gx=%u dbg=%d eng_ok=%d pre=%d",
                 is_ohc ? "OHC" : "PRE", (int)k, d.pc.M, d.pc.wq_off, d.pc.ws_off, d.pc.fmt, d.pc.flags, d.group_x,
                 (int)q4h_dbg_on_, (int)(g_q4h_moe_shared_eng == this), (int)(g_p_q4h_dense_gemm_pre != VK_NULL_HANDLE));
        }"""
)

# 2) Shared: first 4 M>1 (prefill)
replace_once(
    "src/model/qwen4hnl_pipes_moe.cpp",
    """        static int sh_log_n = 0;
        if (sh_log_n < 4 && k == q4h::Q4hMoeKernel::Shared) {
            sh_log_n++;
            logi("[q4k-diag-sh] M=%u mode=%u pre_ok=%d shd_q=%u fmt=%u/%u/%u",
                 d.pc.M, d.pc.mode, (int)pre_ok, d.pc.shd_q, d.pc.fmt_ge, d.pc.fmt_ue, d.pc.fmt_de);
        }""",
    """        static int sh_pre_n = 0;
        if (sh_pre_n < 4 && d.pc.M > 1u && k == q4h::Q4hMoeKernel::Shared) {
            sh_pre_n++;
            logi("[q4k-diag-sh] PRE M=%u mode=%u pre_ok=%d shd_q=%u fmt=%u/%u/%u gx=%u",
                 d.pc.M, d.pc.mode, (int)pre_ok, d.pc.shd_q, d.pc.fmt_ge, d.pc.fmt_ue, d.pc.fmt_de, d.group_x);
        }"""
)

# 3) SSM: first 4 M>1 (prefill)
replace_once(
    "src/model/qwen4hnl_pipes_ssm.cpp",
    """        static int ssm_log_n = 0;
        if (ssm_log_n < 4 && k == q4h::Q4hSsmKernel::NormOut) {
            ssm_log_n++;
            logi("[q4k-diag-ssm] M=%u mode=%u out_fmt=%u wq_off=%u dbg=%d eng_ok=%d pre=%d",
                 d.pc.M, d.pc.mode, d.pc.out_fmt, d.pc.wq_off,
                 (int)q4h_dbg_on_, (int)(g_q4h_moe_shared_eng == this), (int)(g_p_q4h_dense_gemm_pre != VK_NULL_HANDLE));
        }""",
    """        static int ssm_pre_n = 0;
        if (ssm_pre_n < 4 && d.pc.M > 1u && k == q4h::Q4hSsmKernel::NormOut) {
            ssm_pre_n++;
            logi("[q4k-diag-ssm] PRE M=%u mode=%u out_fmt=%u wq_off=%u gx=%u dbg=%d eng_ok=%d pre=%d",
                 d.pc.M, d.pc.mode, d.pc.out_fmt, d.pc.wq_off, d.group_x,
                 (int)q4h_dbg_on_, (int)(g_q4h_moe_shared_eng == this), (int)(g_p_q4h_dense_gemm_pre != VK_NULL_HANDLE));
        }"""
)
print("DONE.")
