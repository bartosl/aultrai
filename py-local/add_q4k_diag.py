#!/usr/bin/env python3
"""One-shot runtime logging for Q4_K fmt and branch routing (C++ only, no repack)."""
import pathlib

ROOT = pathlib.Path(".")

def patch(rel: str, old: str, new: str) -> None:
    p = ROOT / rel
    txt = p.read_text(encoding="utf-8")
    n = txt.count(old)
    if n != 1:
        raise RuntimeError(f"{rel}: expected 1 match, got {n} for:\n{old[:180]}")
    p.write_text(txt.replace(old, new, 1), encoding="utf-8")
    print(f"PATCHED: {rel}")

# 1) pipes_hc.cpp: first 8 DownAct / UpMix dispatches
patch(
    "src/model/qwen4hnl_pipes_hc.cpp",
    "    if (d.pc.M >= 2u && !q4h_dbg_on_ && g_q4h_moe_shared_eng == this && g_p_q4h_quant_m && g_p_q4h_dense_gemm_pre) {",
    """    {
        static int hc_log_n = 0;
        if (hc_log_n < 8 && (k == q4h::Q4hHcKernel::DownAct || k == q4h::Q4hHcKernel::UpMix)) {
            hc_log_n++;
            logi("[q4k-diag-hc] k=%d M=%u wq_off=%u ws_off=%u fmt=%u flags=%u dbg=%d eng_ok=%d pre=%d",
                 (int)k, d.pc.M, d.pc.wq_off, d.pc.ws_off, d.pc.fmt, d.pc.flags,
                 (int)q4h_dbg_on_, (int)(g_q4h_moe_shared_eng == this), (int)(g_p_q4h_dense_gemm_pre != VK_NULL_HANDLE));
        }
    }
    if (d.pc.M >= 2u && !q4h_dbg_on_ && g_q4h_moe_shared_eng == this && g_p_q4h_quant_m && g_p_q4h_dense_gemm_pre) {"""
)

# 2) pipes_moe.cpp: first 4 Shared dispatches
patch(
    "src/model/qwen4hnl_pipes_moe.cpp",
    "    if (pre_ok) {",
    """    {
        static int sh_log_n = 0;
        if (sh_log_n < 4 && k == q4h::Q4hMoeKernel::Shared) {
            sh_log_n++;
            logi("[q4k-diag-sh] M=%u mode=%u pre_ok=%d shd_q=%u fmt=%u/%u/%u",
                 d.pc.M, d.pc.mode, (int)pre_ok, d.pc.shd_q, d.pc.fmt_ge, d.pc.fmt_ue, d.pc.fmt_de);
        }
    }
    if (pre_ok) {"""
)

# 3) pipes_ssm.cpp: first 4 NormOut dispatches
patch(
    "src/model/qwen4hnl_pipes_ssm.cpp",
    "    q4h::Q4hSsmPc pc_override = d.pc;",
    """    {
        static int ssm_log_n = 0;
        if (ssm_log_n < 4 && k == q4h::Q4hSsmKernel::NormOut) {
            ssm_log_n++;
            logi("[q4k-diag-ssm] M=%u mode=%u out_fmt=%u wq_off=%u dbg=%d eng_ok=%d pre=%d",
                 d.pc.M, d.pc.mode, d.pc.out_fmt, d.pc.wq_off,
                 (int)q4h_dbg_on_, (int)(g_q4h_moe_shared_eng == this), (int)(g_p_q4h_dense_gemm_pre != VK_NULL_HANDLE));
        }
    }
    q4h::Q4hSsmPc pc_override = d.pc;"""
)
print("DONE.")
