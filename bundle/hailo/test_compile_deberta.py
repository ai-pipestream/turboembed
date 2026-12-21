import unittest

from compile_deberta import BERT_RECIPE_GROUPS, RECIPE_ORDER, bert_recipe


class BertRecipeTest(unittest.TestCase):
    def test_baseline_adds_nothing(self):
        self.assertEqual(bert_recipe("baseline"), [])

    def test_groups_are_cumulative_in_the_requested_order(self):
        expected = []
        self.assertEqual(RECIPE_ORDER, ("baseline", "a", "b", "c", "d"))
        for group in RECIPE_ORDER[1:]:
            expected.extend(BERT_RECIPE_GROUPS[group])
            self.assertEqual(bert_recipe(group), expected)

    def test_group_contents_are_specific_to_each_experiment(self):
        self.assertIn("layer_norm_decomposition", bert_recipe("a")[0])
        self.assertIn("a16_w16", bert_recipe("a")[1])
        self.assertIn("finetune", bert_recipe("b")[-1])
        self.assertIn("allocator_param", bert_recipe("c")[-3])
        self.assertIn("resources_param", bert_recipe("c")[-2])
        self.assertIn("context_switch_param", bert_recipe("c")[-1])
        self.assertEqual(bert_recipe("d")[-1],
                         "performance_param(compiler_optimization_level=1, optimize_for_batch=1)")

    def test_unknown_group_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "unknown BERT recipe group"):
            bert_recipe("all")


if __name__ == "__main__":
    unittest.main()
