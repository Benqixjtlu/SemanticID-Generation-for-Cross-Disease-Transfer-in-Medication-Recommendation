import unittest

from thesis_starter.prepare_cdrugred import split_patients


class PatientSplitTests(unittest.TestCase):
    def test_repeated_visits_and_file_order_do_not_change_patient_assignment(self):
        records = [
            {"patient_id": str(patient), "visit_id": f"{patient}-{visit}"}
            for patient in range(20)
            for visit in range(1 + patient % 3)
        ]
        splits, assignment = split_patients(records, seed=42)
        _, reversed_assignment = split_patients(list(reversed(records)), seed=42)
        self.assertEqual(assignment, reversed_assignment)
        self.assertEqual(
            [len({row["patient_id"] for row in rows}) for rows in splits.values()],
            [14, 2, 4],
        )
        self.assertEqual(sum(map(len, splits.values())), len(records))
        for name, rows in splits.items():
            self.assertTrue(all(assignment[row["patient_id"]] == name for row in rows))
