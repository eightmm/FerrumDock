import unittest

from assigned_gpu import select_device


class DeviceBindingTests(unittest.TestCase):
    first = dict(uuid="GPU-aaaa", minor_number=0)
    second = dict(uuid="GPU-bbbb", minor_number=1)

    def resolve(self, rows, assigned, visible="0", actual="GPU-bbbb"):
        return select_device(rows, assigned, visible, actual)

    def test_second_card_in_singleton_namespace(self):
        chosen = self.resolve([self.second], "1")
        self.assertEqual(chosen["minor_number"], 1)
        self.assertEqual(chosen["binding_method"], "physical-minor-and-cuda-uuid")

    def test_singleton_ordinal_remap_requires_matching_cuda_uuid(self):
        renamed = dict(self.second, minor_number=0)
        self.assertEqual(self.resolve([renamed], "1")["binding_method"], "single-visible-nvml-and-cuda-uuid")
        with self.assertRaisesRegex(ValueError, "absent"):
            self.resolve([renamed], "1", actual="GPU-aaaa")

    def test_ambiguous_or_conflicting_devices_rejected(self):
        for assigned, visible in (("2","0"), ("0","0"), ("GPU-aaa","0"), ("1","GPU-aaaa"), ("0,1","0")):
            with self.subTest(assigned=assigned, visible=visible), self.assertRaises(ValueError):
                self.resolve([self.first, self.second], assigned, visible)

    def test_uuid_and_multirow_physical_binding(self):
        for assigned in ("1", "GPU-bbb"):
            self.assertEqual(self.resolve([self.first, self.second], assigned)["uuid"], self.second["uuid"])


if __name__ == "__main__":
    unittest.main()
