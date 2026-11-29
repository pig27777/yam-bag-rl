"""Selector effort fallback and physically separate PPO Coverage labels."""

import torch
import warp as wp

from yam_bag_rl.envs.surrogate_v5 import V5Environment
from yam_bag_rl.policy_v5 import ppo
from yam_bag_rl.policy_v5.models import Critic, Policy
from yam_bag_rl.policy_v5.rollout import label_executions


def test_selector_kinematic_fallback_and_independent_coverage(monkeypatch):
    device = "cuda:0"
    with wp.ScopedDevice(device), torch.cuda.stream(wp.stream_to_torch(wp.get_stream(device))):
        env, branches = V5Environment(8,device,visual_dr=True),V5Environment(32,device)
        model = Policy(selector_context=True).to(device)
        engine = ppo.MixedPPO(model,Critic().to(device),411443)
        calls = []
        original = ppo.fork

        def execute(prefix, branch, snapshot, picks):
            result = original(prefix,branch,snapshot,picks)
            calls.append((picks.clone(),result))
            return result

        monkeypatch.setattr(ppo,"fork",execute)
        batch,outcome,_ = engine.collect(env,branches,116389,5_200_000)
        for boundary in (batch.inputs.start,batch.inputs.h0,batch.inputs.end):
            boundary.effort_valid.zero_()
        both, kin = model(batch.inputs),model(batch.inputs,kin_only=True)
        wp.synchronize_device(device)

    assert len(calls) == 2 and outcome is calls[0][1]
    assert not torch.equal(calls[0][0],calls[1][0])
    assert torch.equal(batch.actions,calls[0][0])
    expected, mask = label_executions(*calls[1],batch.inputs.candidates.shape[1])
    torch.testing.assert_close(batch.labels,expected)
    assert torch.equal(batch.label_mask,mask)
    torch.testing.assert_close(both.logits,kin.logits,atol=0.,rtol=0.)
