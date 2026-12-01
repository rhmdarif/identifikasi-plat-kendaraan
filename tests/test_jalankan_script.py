import subprocess
import sys
from pathlib import Path

import pytest

AKAR = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("nama", ["evaluasi", "aplikasi", "siapkan_data", "latih_plat"])
def test_script_bisa_dimuat_langsung(nama, tmp_path):
    """`python scripts/<nama>.py` harus bisa mengimpor paket scripts dari folder mana pun."""
    kode = f"import runpy; runpy.run_path({str(AKAR / 'scripts' / (nama + '.py'))!r}, run_name='uji')"
    r = subprocess.run([sys.executable, "-I", "-c", kode], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-500:]
