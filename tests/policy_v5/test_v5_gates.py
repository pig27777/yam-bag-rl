"""The twelve V5 launch gates. Physical cases use real CUDA integration."""

from dataclasses import replace

import pytest
import torch
import warp as wp

from yam_bag_rl.envs.surrogate_v5 import FIRST_FRAMES, FRAMES, PRE_FRAMES, Boundary, V5Environment
from yam_bag_rl.policy_v5.models import Critic, Inputs, Policy, masked_categorical
from yam_bag_rl.policy_v5.ppo import (
    MixedPPO, conditional_kl, continuous_logp, current_logp, returns_no_discount, rloo,
)
from yam_bag_rl.policy_v5.rollout import Batch, collect_prefix, fork


def data_factory(b=4):
    generator = torch.Generator().manual_seed(33)
    h = torch.randn(b,FRAMES,62,generator=generator)*.30
    geom = torch.tensor([-.03,-.225,.012,1,0,0,0,1,0,.111,.083,.012])
    geometry = geom.repeat(b,1)
    phase = torch.cat((torch.zeros(PRE_FRAMES),torch.ones(18),2*torch.ones(13),
                       3*torch.ones(13),4*torch.ones(25))).long().repeat(b,1)
    valid = torch.ones(b,FRAMES,dtype=torch.bool)
    clock = torch.arange(FRAMES).float()[None].expand(b,-1)*.04
    flags = torch.rand(b,7,generator=generator)>.2
    observations = [Boundary(geometry,h[:,:t].clone(),valid[:,:t],phase[:,:t],clock[:,:t],
                             h[:,t-1],flags,None) for t in (PRE_FRAMES,FIRST_FRAMES,FRAMES)]
    c = torch.randn(b,32,11,generator=generator)*.22
    mask = torch.ones(b,32,dtype=torch.bool)
    mask[:,28:] = False
    return Inputs(*observations,c,mask)


def old_batch(policy,x):
    with torch.no_grad():
        old = policy(x)
        b = len(old.mean)
        raw = old.mean+.093
        picks = torch.tensor([0,1,2,3])[None].expand(b,-1)
        valid = torch.ones(b,3,dtype=torch.bool)
        valid[1,1] = False
        c = continuous_logp(old.mean,old.logstd,raw,policy.action_mask)
        d = masked_categorical(old.logits,x.candidate_mask)[0].gather(1,picks)
        task = torch.tensor([[.5,.2,.3]]).expand(b,-1)*valid
        delta = rloo(torch.tensor([[1.,0.,0.,1.]]).expand(b,-1))
        labeled = torch.zeros_like(x.candidate_mask)
        labeled[:,0] = True
        return Batch(x,torch.zeros(b,3,48),raw,picks,valid,old.mean,old.logstd,old.logits,c,d,task,task,
                     delta,torch.ones_like(old.logits),labeled)


def test_01_ratio_identity():
    network = Policy()
    d = old_batch(network,data_factory())
    out = network(d.inputs)
    p0,p2,_,_ = current_logp(out,d,network.action_mask)
    torch.testing.assert_close((p0-d.old_p0p1).exp(),torch.ones_like(p0),rtol=0,atol=2.e-6)
    torch.testing.assert_close((p2-d.old_p2).exp(),torch.ones_like(p2),rtol=0,atol=2.e-6)
    torch.testing.assert_close(conditional_kl(out,d,network.action_mask),torch.zeros(3),rtol=0,atol=1.e-7)


def test_02_skip_returns():
    r = torch.tensor([[-.02,10.,.96]])
    s = torch.tensor([[True,False,True]])
    a = returns_no_discount(r,s)
    explicit = returns_no_discount(r[:,[0,2]],s[:,[0,2]])
    torch.testing.assert_close(a[:,[0,2]],explicit,rtol=0,atol=0)
    v = torch.tensor([[.3,8.,.7]])
    torch.testing.assert_close((a-v).masked_fill(~s,0.)[:,[0,2]],explicit-v[:,[0,2]],rtol=0,atol=0)
    assert a[0,1] == 0


def test_03_no_invalid_gradient():
    m = torch.zeros(3,2,13,requires_grad=True)
    s = torch.zeros_like(m,requires_grad=True)
    mask = Policy().action_mask
    active = torch.tensor([[1.,0.],[1.,0.],[1.,0.]])
    (continuous_logp(m,s,torch.full_like(m,.42),mask)*active).sum().backward()
    assert m.grad[:,1].count_nonzero() == s.grad[:,1].count_nonzero() == 0
    assert m.grad[:,0,~mask[0]].count_nonzero() == s.grad[:,0,~mask[0]].count_nonzero() == 0
    assert m.grad[:,0,mask[0]].count_nonzero() > 0


def test_04_full_bptt():
    network = Policy()
    x = data_factory()
    x.h0.history.requires_grad_()
    logits = network(x).logits
    logits[:,0].square().sum().backward()
    assert x.h0.history.grad.norm() > 0
    assert network.history.kin.start.weight.grad.norm() > 0
    assert network.actor0[-1].weight.grad is None
    assert network.actor1[-1].weight.grad is None


def test_05_privilege_isolation():
    network,critic = Policy(),Critic()
    x = data_factory()
    with torch.no_grad():
        ref = network(x)
        a = critic(ref.hidden,ref.context,torch.zeros(len(x.candidates),3,48))
        b = critic(ref.hidden,ref.context,torch.randn(len(x.candidates),3,48))
        actual = network(x)
    assert not torch.equal(a,b)
    for name in ("mean","logstd","logits","success"):
        assert torch.equal(getattr(ref,name),getattr(actual,name))


def test_06_candidate_permutation():
    network = Policy().eval()
    x = data_factory()
    with torch.no_grad():
        a = network(x)
        p = torch.randperm(32)
        alt = replace(x,candidates=x.candidates[:,p],candidate_mask=x.candidate_mask[:,p])
        b = network(alt)
    a_proj = masked_categorical(a.logits,x.candidate_mask)[1]
    b_proj = masked_categorical(b.logits,alt.candidate_mask)[1]
    torch.testing.assert_close(a_proj[:,p],b_proj,atol=2.e-7,rtol=0)
    torch.testing.assert_close(a.success.sigmoid()[:,p],b.success.sigmoid(),atol=2.e-7,rtol=0)


def test_07_empty_candidate():
    from yam_bag_rl.policy_v5.rollout import categorical_sample
    x = data_factory()
    x.candidate_mask.zero_()
    logits = Policy()(x).logits
    log,prob,active = masked_categorical(logits,x.candidate_mask)
    assert bool(log.isfinite().all()) and prob.count_nonzero() == 0 and active.count_nonzero() == 0
    assert bool((categorical_sample(logits,x.candidate_mask,4,None)==-1).all())


@pytest.fixture(scope="module")
def cuda_environment():
    if not torch.cuda.is_available():
        pytest.fail("Physical V5 gates require the project CUDA Torch runtime")
    with wp.ScopedDevice("cuda:0"), torch.cuda.stream(wp.stream_to_torch(wp.get_stream("cuda:0"))):
        yield V5Environment(8), V5Environment(32), Policy().cuda().eval()


def test_08_identical_action_clone(cuda_environment):
    env,branch,network = cuda_environment
    p = collect_prefix(env,network,7001,9032,probe="none")
    snap = env.snapshot_try()
    pick = torch.zeros(8,4,device="cuda",dtype=torch.long)
    observed = fork(p,branch,snap,pick)
    assert bool(observed["physics_validity"].all()) and bool(observed["task_success"].any())
    for key in ("physics_validity","task_success","ever_captured","regime"):
        x = observed[key]
        torch.testing.assert_close(x,x[:,:1].expand_as(x),rtol=0,atol=0)
    for key,atol in (("peak_clearance_m",1.e-4),("peak_tension_N",1.e-3)):
        x = observed[key]
        torch.testing.assert_close(x,x[:,:1].expand_as(x),rtol=0,atol=atol)


def test_09_effort_dropout_fallback():
    network = Policy()
    x = data_factory()
    for v in (x.start,x.h0,x.end):
        v.effort_valid.zero_()
    a,b = network(x),network(x,kin_only=True)
    for name in ("mean","logits","success"):
        value = getattr(a,name)
        assert bool(value.isfinite().all())
        torch.testing.assert_close(value,getattr(b,name),atol=0,rtol=0)


def test_10_buffer_integrity(cuda_environment):
    env,_,network = cuda_environment
    p = collect_prefix(env,network,1944,9216,probe="fixed")
    capture = [p.inputs.start.geometry,p.inputs.h0.history,p.inputs.end.history,p.inputs.h0.effort_valid,
               p.inputs.end.timestamps,p.inputs.candidates,p.inputs.candidate_mask]
    owned = [v.clone() for v in capture]
    env.execute(torch.zeros(8,device="cuda",dtype=torch.long))
    env.reset_policy(4153,9400,training=True)
    for x,y in zip(capture,owned,strict=True):
        assert torch.equal(x,y)
    assert p.inputs.candidates.data_ptr() != wp.to_torch(env.motion.candidates).data_ptr()
    visible = env.geometry()
    candidates, mask = env.proposals(visible)
    wp.to_torch(env.scene.hidden).fill_(123.)
    permuted_private_candidates, permuted_private_mask = env.proposals(visible)
    assert torch.equal(candidates,permuted_private_candidates)
    assert torch.equal(mask,permuted_private_mask)
    torch.testing.assert_close(env.proposals(visible)[0],candidates,rtol=0,atol=0)


def test_11_kl_isolation_and_rollback():
    torch.manual_seed(8)
    network = Policy()
    ppo = MixedPPO(network,Critic(),339)
    data = old_batch(network,data_factory())
    before = {k:v.clone() for k,v in network.state_dict().items()}
    ppo.opt.param_groups[0]["lr"] = 1.
    log = ppo.update(data,minibatch=4,epochs=1)["epochs"][0]
    assert len(log["kl"]) == 3 and log["disposition"] == "rollback"
    assert len(ppo.opt.state) == 0
    assert all(torch.equal(v,before[k]) for k,v in network.state_dict().items())


def test_12_no_fake_pinch(cuda_environment):
    env,branch,network = cuda_environment
    p = collect_prefix(env,network,7001,9032,probe="none")
    output = fork(p,branch,env.snapshot_try(),torch.zeros(8,4,device="cuda",dtype=torch.long))
    flat = output["regime"] == 3
    assert bool(flat.any())
    assert bool((output["physics_validity"][flat]==1).all())
    assert bool((output["ever_captured"][flat]==0).all())
    assert bool((output["task_success"][flat]==0).all())
    assert bool((output["low_slack_closure"][flat]>0).all())
