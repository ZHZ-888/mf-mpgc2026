import tempfile
import unittest

from functions.hpc_utils import get_mrm_insertion_counts


class TestMrmInsertionCounts(unittest.TestCase):
    def test_counts_entries_within_window(self):
        fcd = """<fcd-export>
<timestep time="179.90"><vehicle id="r0" lane="ws_0" pos="20"/><vehicle id="r_pre" lane="ws_1" pos="40"/></timestep>
<timestep time="180.00"><vehicle id="m0" lane="ws_1" pos="10"/><vehicle id="r0" lane="ws_1" pos="20"/><vehicle id="m1" lane="ws_1" pos="30"/><vehicle id="r_pre" lane="ws_1" pos="40"/></timestep>
<timestep time="180.10"><vehicle id="m0" lane="ws_1" pos="11"/><vehicle id="r0" lane="ws_1" pos="21"/><vehicle id="m1" lane="ws_1" pos="31"/><vehicle id="r1" lane="ws_0" pos="19"/></timestep>
<timestep time="180.20"><vehicle id="m0" lane="ws_1" pos="12"/><vehicle id="r1" lane="ws_1" pos="20"/><vehicle id="r0" lane="ws_1" pos="22"/><vehicle id="m1" lane="ws_1" pos="32"/></timestep>
<timestep time="1499.90"><vehicle id="r2" lane=":c1_0_0" pos="2"/><vehicle id="r3" lane="ws_0" pos="21"/></timestep>
<timestep time="1500.00"><vehicle id="m2" lane="ws_1" pos="10"/><vehicle id="r2" lane="ws_1" pos="20"/><vehicle id="m3" lane="ws_1" pos="30"/><vehicle id="r3" lane="ws_0" pos="21"/></timestep>
<timestep time="1500.10"><vehicle id="m2" lane="ws_1" pos="11"/><vehicle id="r3" lane="ws_1" pos="21"/><vehicle id="m3" lane="ws_1" pos="31"/></timestep>
</fcd-export>"""

        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml") as xml_file:
            xml_file.write(fcd)
            xml_file.flush()
            result = get_mrm_insertion_counts(xml_file.name, warmup_time=180, st=1500)

        self.assertEqual(result, (3, 2, {"r0", "r1", "r2"}))


if __name__ == "__main__":
    unittest.main()
