driver_version=595.112.07
driver_run_url=https://download.nvidia.com/XFree86/Linux-x86_64/$driver_version/NVIDIA-Linux-x86_64-$driver_version.run
driver_run_sha256=1a38ecd538a2da6232a7330184063af59e9fc946c908cca555bd07909848b9f0
modules_tag=$driver_version
modules_commit=2e8dd6c0bbd2e08194b96abeb5c319717cd13682
modules_url=https://github.com/NVIDIA/open-gpu-kernel-modules/archive/refs/tags/$modules_tag.tar.gz
modules_sha256=6bf8f19b9d7fa6ca0029100fe09f8a72d413df67e08ad4428b1b358ec10d28c0
nvrtc_version=13.2.86
nvrtc_url=https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvrtc/linux-x86_64/cuda_nvrtc-linux-x86_64-$nvrtc_version-archive.tar.xz
nvrtc_sha256=6e0661e31a43c22ad030637adeb881822249ffb2a14a19691828f117f5ab2de9
driver_libs=(
    libcuda.so.$driver_version
    libnvidia-ptxjitcompiler.so.$driver_version
    libnvidia-gpucomp.so.$driver_version
    libnvidia-nvvm.so.$driver_version
    libnvidia-tileiras.so.$driver_version
    libnvidia-ml.so.$driver_version
)
gsp_firmware=(gsp_ga10x.bin gsp_tu10x.bin)
kernel_modules=(nvidia nvidia-uvm)
