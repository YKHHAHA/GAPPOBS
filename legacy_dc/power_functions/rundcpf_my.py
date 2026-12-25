from os.path import dirname, join
from pypower.ppoption import ppoption
from legacy_dc.power_functions.runpf_my import runpf_my
import warnings
import numpy as np
from pypower.idx_bus import VA
import os
import sys
from contextlib import contextmanager, nullcontext
from scipy.linalg import LinAlgWarning
from scipy.sparse.linalg import MatrixRankWarning
@contextmanager
def suppress_stdout_stderr():
    """
    一个用于临时屏蔽标准输出和标准错误的上下文管理器。
    它可以屏蔽掉由底层C/Fortran库打印到终端的信息。
    """
    # 保存原始的 stdout 和 stderr
    original_stdout_fd = sys.stdout.fileno()
    original_stderr_fd = sys.stderr.fileno()
    saved_stdout = os.dup(original_stdout_fd)
    saved_stderr = os.dup(original_stderr_fd)
    # 打开一个指向"黑洞"的文件描述符
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        # 将 stdout 和 stderr 重定向到"黑洞"
        os.dup2(devnull_fd, original_stdout_fd)
        os.dup2(devnull_fd, original_stderr_fd)

        # 执行 with 块中的代码
        yield
    finally:
        # 无论如何，最后都恢复原始的 stdout 和 stderr
        os.close(devnull_fd)
        os.dup2(saved_stdout, original_stdout_fd)
        os.dup2(saved_stderr, original_stderr_fd)
        os.close(saved_stdout)
        os.close(saved_stderr)

def rundcpf_my(casedata=None, ppopt=None, fname='', solvedcase=''):
    """
    运行直流潮流，并返回结果以及一个更可靠的成功标志，
    该标志会考虑奇异矩阵警告和结果中的NaN/Inf值。
    """
    if casedata is None:
        # 考虑如果 casedata 为 None 时，是否应直接返回错误或默认失败
        # print("警告 (rundcpf_my): 未提供 casedata。")
        # 为了与原函数行为保持一定一致性，这里加载默认case，但实际应用中应确保casedata有效
        casedata = join(dirname(__file__), 'case9')  # 或者抛出错误
        if not isinstance(casedata, dict):  # 如果默认case是文件名，loadcase会在runpf_my中处理
            pass

    current_ppopt = ppoption(ppopt, PF_DC=True)  # 确保DC选项被设置

    actual_dc_success = True  # 初始化自定义的成功标志为 True
    results_dict = None
    original_success_flag = False  # runpf_my 返回的原始成功标志

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", UserWarning)  # 捕获 MatrixRankWarning
        warnings.simplefilter("always", RuntimeWarning)  # 有时NaN/Inf操作会触发RuntimeWarning

        try:
            # 调用你现有的 runpf_my
            with nullcontext():
                pf_output = runpf_my(casedata, current_ppopt, fname, solvedcase)

            # runpf_my 返回 (results, success)
            if isinstance(pf_output, tuple) and len(pf_output) >= 2:
                results_dict = pf_output[0]
                original_success_flag = bool(pf_output[1])
                # 对于DC潮流，runpf_my 中的 success 通常硬编码为 1
                # 所以我们主要依赖下面的检查
            else:
                # 如果返回格式不符合预期，标记为失败
                # print("警告 (rundcpf_my): runpf_my 返回格式未知。")
                results_dict = pf_output if isinstance(pf_output, dict) else {}  # 尝试获取结果字典
                actual_dc_success = False

            # 检查捕获到的警告
            if actual_dc_success:  # 仅当尚未标记为失败时检查警告
                for warning_msg in caught_warnings:
                    if issubclass(warning_msg.category, (LinAlgWarning, MatrixRankWarning)) and \
                            ("singular" in str(warning_msg.message).lower() or \
                             "ill-conditioned" in str(warning_msg.message).lower()):
                        # print(f"rundcpf_my: 检测到奇异或病态矩阵警告: {warning_msg.message}")
                        actual_dc_success = False
                        break  # 一旦检测到关键警告，即可标记失败

            # 即使原始标志为成功且没有捕获到特定警告，仍需检查结果的数值有效性
            if actual_dc_success:  # 仅在尚未标记为失败时检查结果
                if results_dict and isinstance(results_dict.get('bus'), np.ndarray) and results_dict['bus'].size > 0:
                    # 检查电压相角列 (VA) 是否包含NaN或Inf
                    if np.isnan(results_dict['bus'][:, VA]).any() or \
                            np.isinf(results_dict['bus'][:, VA]).any():
                        # print("rundcpf_my: 电压相角结果中检测到 NaN/Inf。")
                        actual_dc_success = False
                elif not results_dict or not isinstance(results_dict.get('bus'), np.ndarray) or results_dict[
                    'bus'].size == 0:
                    # print("rundcpf_my: 潮流计算未返回有效的母线数据。")
                    actual_dc_success = False  # 没有有效的母线结果也算失败

        except Exception as e:
            # print(f"rundcpf_my: 在调用runpf_my或处理其结果时发生错误: {e}")
            actual_dc_success = False
            # 尝试构建一个最小的results_dict以避免下游代码崩溃
            if isinstance(casedata, dict):
                results_dict = {'bus': casedata.get('bus', np.array([])),
                                'branch': casedata.get('branch', np.array([])),
                                'gen': casedata.get('gen', np.array([])),
                                'baseMVA': casedata.get('baseMVA', 100.0),
                                'success': 0, 'et': 0}  # 添加success和et字段
            else:  # 如果casedata不是字典，无法填充
                results_dict = {'success': 0, 'et': 0, 'bus': np.array([]), 'branch': np.array([]), 'gen': np.array([])}

    # 确保 results_dict 至少是一个包含 'success' 键的字典
    if not isinstance(results_dict, dict):
        results_dict = {}
    results_dict['success'] = actual_dc_success  # 用我们更可靠的标志覆盖（或添加）'success'字段

    return results_dict, actual_dc_success