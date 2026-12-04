"""Lets ROBOLAB_VULKAN_ICD name the NVIDIA Vulkan ICD file, for machines whose driver install has none in the system
paths (a compute-only install). Off unless the variable is set.
    python patch_robolab_icd.py <PEAR checkout>
"""
import sys

path = f"{sys.argv[1]}/pear/envs/robolab/apps.py"
source = open(path).read()
old = (
    '    VULKAN_ICD_PATHS = (Path("/etc/vulkan/icd.d/nvidia_icd.json"), '
    'Path("/usr/share/vulkan/icd.d/nvidia_icd.json"))\n'
)
new = old + (
    "    # FlashRobo: a compute-only driver install has no ICD in the system paths;\n"
    "    # ROBOLAB_VULKAN_ICD names one extracted from the driver's runfile (same driver version)\n"
    '    if os.environ.get("ROBOLAB_VULKAN_ICD"):\n'
    '        VULKAN_ICD_PATHS = (Path(os.environ["ROBOLAB_VULKAN_ICD"]), *VULKAN_ICD_PATHS)\n'
)
if "ROBOLAB_VULKAN_ICD" in source:
    print("already patched")
else:
    assert source.count(old) == 1, "the line to patch was not found exactly once"
    open(path, "w").write(source.replace(old, new))
    print("patched")
