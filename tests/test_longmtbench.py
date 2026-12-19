from __future__ import annotations

import unittest

from scopeledger.run_longmtbench_program import frozen_execution_route


class LongMTBenchProgramRouteTest(unittest.TestCase):
    def test_raw_program_uses_frozen_execution_contract(self) -> None:
        program = {
            "target": "count",
            "operator": "cardinality",
            "atoms": ["items mentioned"],
        }
        self.assertTrue(frozen_execution_route({}, program))

    def test_explicit_frontend_route_is_preserved(self) -> None:
        program = {
            "target": "count",
            "operator": "cardinality",
            "atoms": ["items mentioned"],
        }
        self.assertFalse(
            frozen_execution_route({"compiler_operator_route": "compile_cardinality"}, program)
        )
        self.assertTrue(
            frozen_execution_route({"compiler_operator_route": "execute_cardinality"}, program)
        )


if __name__ == "__main__":
    unittest.main()
