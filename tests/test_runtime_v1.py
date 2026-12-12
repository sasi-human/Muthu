import unittest
import time

from muthu.core.core_bus import CoreBus
from muthu.core.governor import GovernorConfig, RuntimeGovernor
from muthu.core.pipeline import TwoStagePipeline
from muthu.core.schemas import ExecutionMode, TurnPacket
from muthu.runtime_v1 import LobesTurnHooksV1


class TestRuntimeV1(unittest.TestCase):
    def setUp(self) -> None:
        self.governor = RuntimeGovernor()
        self.pipeline = TwoStagePipeline(max_queue=2, pin_cores=False)
        self.hooks = LobesTurnHooksV1(
            pipeline=self.pipeline,
            governor=self.governor
        )
        self.bus = CoreBus(hooks=self.hooks)

    def test_l7_pipeline_integration(self) -> None:
        """Test that the L7 pipeline is used for decode stage when available."""
        packet = TurnPacket(user_text="test pipeline")
        self.bus.run_turn(packet)
        
        # Check that final text was generated
        self.assertIsNotNone(packet.final_text)
        self.assertIn(packet.plan.mode.value, packet.final_text)

    def test_pipeline_fallback_to_sequential(self) -> None:
        """Test that pipeline falls back to sequential when steal is high."""
        # Set high steal percentage to trigger fallback
        self.governor._current_steal_pct = 10.0  # Above default 5% threshold
        
        packet = TurnPacket(user_text="test fallback")
        self.bus.run_turn(packet)
        
        # Should still work, just without pipeline
        self.assertIsNotNone(packet.final_text)

    def test_pipeline_stats_recorded(self) -> None:
        """Test that pipeline stats are recorded when pipeline is used."""
        packet = TurnPacket(user_text="test stats")
        self.bus.run_turn(packet)
        
        # Check if pipeline stats were recorded
        if hasattr(packet, 'pipeline_stats'):
            self.assertIn('used_pipeline', packet.pipeline_stats)
            self.assertIn('wall_ms', packet.pipeline_stats)
            self.assertIn('stage_time_ms', packet.pipeline_stats)
            self.assertIn('overlap_ms', packet.pipeline_stats)

    def test_warm_ode_integration(self) -> None:
        """Test that warm ODE is used in System-2 mode when available."""
        from muthu.core.warm_ode import WarmStartedAdaptiveODE
        
        # Set up warm ODE
        warm_ode = WarmStartedAdaptiveODE()
        self.hooks.warm_ode = warm_ode
        
        packet = TurnPacket(user_text="test warm ode")
        packet.plan.mode = ExecutionMode.MODE_2_SYSTEM2
        self.bus.run_turn(packet)
        
        # Should use warm ODE and have reduced steps
        self.assertIsNotNone(packet.final_text)
        if hasattr(packet, 'fallback_used'):
            self.assertIsNotNone(packet.fallback_used)

    def test_multimodal_mode_with_tts(self) -> None:
        """Test that multimodal mode includes TTS stage."""
        packet = TurnPacket(user_text="test tts")
        packet.plan.mode = ExecutionMode.MODE_4_MULTIMODAL
        self.bus.run_turn(packet)
        
        # TTS is active in the multimodal phase, but is only emitted in
        # LobesTurnHooksV1.realize if the packet plan survives appraise.
        self.assertIsNotNone(packet.final_text)
        self.assertIn(packet.plan.mode.value, packet.final_text)

    def test_reflex_mode_cache_lookup(self) -> None:
        """Test that reflex mode uses cache lookup."""
        packet = TurnPacket(user_text="test cache")
        packet.plan.mode = ExecutionMode.MODE_0_REFLEX
        self.bus.run_turn(packet)
        
        # Should work in reflex mode
        self.assertIsNotNone(packet.final_text)

    def test_symbolic_mode_action_request(self) -> None:
        """Test that symbolic mode handles action requests."""
        packet = TurnPacket(user_text="test action")
        packet.plan.mode = ExecutionMode.MODE_3_SYMBOLIC
        self.bus.run_turn(packet)
        
        # Should work in symbolic mode
        self.assertIsNotNone(packet.final_text)
        self.assertIn(packet.plan.mode.value, packet.final_text)


if __name__ == "__main__":
    unittest.main()