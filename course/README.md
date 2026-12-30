# HPCG SpMV/CSR 课程实验

上游版本为 HPCG 3.1，基线源代码由 Git 提交固定为 114602d458d1034faa52b71e4c15aba9b3a17698。本目录提供基线操作，构建取自该提交的 Git archive。

## 复现 CPU/OpenMP 基线

依赖 Linux 上的 Python 3.10+、Git、GNU Make、GNU tar、/usr/bin/g++、libgomp 和 taskset。使用上游 GCC_OMP 配方，项目路径避免空格以兼容上游 configure。从核心仓库根目录执行以下命令，输出目录需为新路径。

    python3 course/run_baseline.py ../baseline-rerun --cpus 0,2,4,6 --grid 64 --seconds 5 --repeats 5
    python3 course/summarize_baseline.py ../baseline-rerun ../baseline-rerun/runs.csv

根据本机允许的 vCPU 列表调整 --cpus，或省略参数以选取前四个可用 vCPU。脚本用同一套参数完成一次预热和五次可比的进程运行，保存编译命令、二进制摘要、运行库、控制台输出及 HPCG 自带的日志和报告。汇总脚本核对网格、进程数、线程数、各线程亲和性、四项数值校验和参考 SpMV 标记，并从原始字段生成 CSV。

HPCG 自带的参考测试已涵盖数值正确性。复现汇总以中位数和最小值至最大值报告波动。SpMV 的单次平均时延用累计 SpMV 计时除以本轮顶层调用次数。HPCG 课程短跑按上游格式报告数值校验和 GFLOP/s，官方发布需要更长的计时与规定问题规模。

所有运行产物位于所指定的输出目录。临时源码、对象文件和可执行文件位于核心仓库同级的 build 目录。技术证据和报告在配套资料仓库。
