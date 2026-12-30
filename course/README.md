# HPCG SpMV/CSR 课程实验

上游版本为 HPCG 3.1，基线源代码由 Git 提交固定为 114602d458d1034faa52b71e4c15aba9b3a17698。本目录提供基线操作，构建取自该提交的 Git archive。

## 复现 CPU/OpenMP 基线

依赖 Linux 上的 Python 3.10+、Git、GNU Make、GNU tar、/usr/bin/g++、libgomp 和 taskset。使用上游 GCC_OMP 配方，项目路径避免空格以兼容上游 configure。从核心仓库根目录执行以下命令，输出目录需为新路径。

    python3 course/run_baseline.py ../baseline-rerun --cpus 0,2,4,6 --grid 64 --seconds 5 --repeats 5
    python3 course/summarize_baseline.py ../baseline-rerun ../baseline-rerun/runs.csv

根据本机允许的 vCPU 列表调整 --cpus，或省略参数以选取前四个可用 vCPU。脚本用同一套参数完成一次预热和五次可比的进程运行，保存编译命令、二进制摘要、运行库、控制台输出及 HPCG 自带的日志和报告。汇总脚本核对网格、进程数、线程数、各线程亲和性、四项数值校验和参考 SpMV 标记，并从原始字段生成 CSV。

HPCG 自带的参考测试已涵盖数值正确性。复现汇总以中位数和最小值至最大值报告波动。SpMV 的单次平均时延用累计 SpMV 计时除以本轮顶层调用次数。HPCG 课程短跑按上游格式报告数值校验和 GFLOP/s，官方发布需要更长的计时与规定问题规模。

所有运行产物位于所指定的输出目录。临时源码、对象文件和可执行文件位于核心仓库同级的 build 目录。技术证据和报告在配套资料仓库。

## 复现紧凑 CSR 对照

对照需要原基线的 settings.txt。它记录了网格、固定线程、vCPU 掩码和 ACTIVE 策略，可用前面的基线命令生成。准备和上一阶段一致的供电策略，从核心仓库根目录执行。

    python3 course/compare_csr.py ../baseline-rerun/settings.txt ../csr-rerun/raw --csr-revision ed3fd01206a35e68e4eb722d9c62a6f5659acaa9
    python3 course/summarize_csr.py ../csr-rerun/raw ../csr-rerun/analysis

可加 --reference-binary 指定与 settings.txt 的摘要完全一致的既有基线可执行文件。未指定时，脚本用同一上游配方从固定提交重新构建。正式计时前先运行精准逐行 CSR 对照，再运行两版 HPCG 的数值验证。计时采用一次预热和六对交错重复。上游报告记录优化入口转换时间及保留的缓冲区大小。

## 验证最细层 SYMGS 波前并行

波前版本的源码提交为 1bacbe75f325e878ce11db91d7660014d943942d。依赖分组由实际本地非零结构生成，粗网格仍走上游 ComputeMG_ref。测试程序在生成的 64³ 矩阵上检查波次覆盖、非零边依赖顺序及六组逐元素结果，并用与基准分离的测试编译选项验证有限性。

从核心仓库根目录执行下面的命令，原 CSR 可执行文件与相邻对象文件来自上一阶段构建，materials 指向资料仓库。

    python3 course/compare_symgs_wavefront.py /path/to/csr-build/bin/xhpcg ../materials/experiments/compact-csr/raw ../materials/experiments/symgs-wavefront/wavefront_observer.cpp ../symgs-wavefront-rerun/raw --wavefront-revision 1bacbe75f325e878ce11db91d7660014d943942d
    python3 ../materials/experiments/symgs-wavefront/summarize_wavefront.py ../symgs-wavefront-rerun/raw ../symgs-wavefront-rerun/analysis

脚本先完成逐元素和两版完整数值验证，再分开执行原生 MG/CG 与链接包装的 SYMGS 对照。同一系列各预热一次，再交错测六对。运行前在宿主固定平衡方案和供电，正式结果使用同一供电条件的对照。
