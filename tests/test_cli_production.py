"""Production inputs, fixed-update training, checkpoint replay and raw products."""
from pathlib import Path
from types import SimpleNamespace
import json
import shutil
import warnings

import numpy as np
import pytest
import torch

from torchsx.cli import _pipeline as P, train, merge_nn
from tests.test_amortized_training import _synthetic
from tests.test_cli_pipeline import _stack, _DataArgs
from tests.test_measurement_sources import stream_file


@pytest.mark.parametrize('module', [train, merge_nn])
def test_split_inputs(module):
    parser = module._build_parser()
    prefix = [] if module is train else ['model.pt']
    a = parser.parse_args(prefix + ['--split','dark=dark.stream','--split','light=light.stream','-o','run'])
    assert P._splits_from_args(a) == [('dark',Path('dark.stream')),('light',Path('light.stream'))]
    a = parser.parse_args(prefix + ['combined.stream','--split-file','custom.split','-o','run'])
    assert a.split_file == Path('custom.split') and a.unassigned is None
    assert parser.parse_args(prefix + ['x.stream','--unassigned','drop','-o','run']).unassigned == 'drop'


def test_inputs_of_one_name_form_one_dataset(tmp_path, monkeypatch):
    def parse(*argv):
        return P._splits_from_args(train._build_parser().parse_args([*argv, '-o', 'run']))
    pooled = parse('--split','dark=a.stream','--split','light=c.stream','--split','dark=b.stream')
    assert pooled == [('dark',Path('a.stream')),('light',Path('c.stream')),('dark',Path('b.stream'))]
    assert P._dataset_names(pooled) == ['dark','light']
    bare = parse('a.stream','b.stream')
    assert bare == [('',Path('a.stream')),('',Path('b.stream'))] and P._dataset_names(bare) == ['']
    assert parse('a.stream','b.stream','--split-file','custom.split') == bare
    for bad in (('--split','dark=a.stream','b.stream'),
                ('--split','dark=a.stream','--split','light=b.stream','--split-file','custom.split'),
                ('--split',f'{P.UNASSIGNED}=a.stream')):
        with pytest.raises(SystemExit):
            parse(*bad)
    # a pattern is expanded here, in sorted order; a file of that very name is taken as it is
    monkeypatch.chdir(tmp_path)
    for name in ('run2.stream','run1.stream','other.sfx','odd[1].stream'):
        (tmp_path/name).touch()
    assert parse('--split','dark=run*.stream','--split','light=other.sfx','--split','dark=odd[1].stream') == [
        ('dark',Path('run1.stream')),('dark',Path('run2.stream')),('light',Path('other.sfx')),
        ('dark',Path('odd[1].stream'))]
    with pytest.raises(SystemExit, match='matches no file'):
        parse('--split','dark=none*.stream')


def test_updates_follow_the_share_of_the_patterns_of_no_dataset():
    def states(n_conditions, share, steps=400):
        tr = SimpleNamespace(n_conditions=n_conditions, unassigned_share=share)
        return [train._state_of_step(tr, i) for i in range(steps)]
    # every pattern in a dataset: the states take turns, one draw per round
    assert states(2, None, 6) == [(0,0),(1,0),(0,1),(1,1),(0,2),(1,2)]
    for n, share in ((3, 0.25), (3, 0.9), (2, 0.5), (4, 0.01), (2, 0.0)):
        got = states(n, share)
        per = np.bincount([k for k, _ in got], minlength=n)
        assert per[-1] == int(400 * share)                      # the last state, by its share
        assert per[:-1].max() - per[:-1].min() <= 1             # the datasets, evenly
        assert len({draw for _, draw in got}) == 400            # no batch drawn twice
        # spread over the run rather than bunched
        assert abs(sum(k == n - 1 for k, _ in got[:200]) - 200 * share) <= 1

    condition = torch.tensor([0, 0, 1, 2, 2, 2, 2, 0])
    tr = SimpleNamespace(n_conditions=3, condition=condition, train_crystals=torch.arange(7))
    assert train.unassigned_share(tr, ['dark', 'light', P.UNASSIGNED]) == pytest.approx(4 / 7)
    assert train.unassigned_share(tr, ['dark', 'light', 'late']) is None
    assert train.unassigned_share(tr, []) is None


def test_patterns_of_no_dataset_train_and_are_not_merged(tmp_path, monkeypatch, capsys):
    prep,_,*_=_synthetic(n_hkl=20,n_xtal=40,per=10,n_cond=2)
    # every fourth crystal is a pattern of no dataset, and every eighth is in both
    i=torch.arange(prep.obs_info.n_crystals)
    free=i%4==3
    member=torch.stack([(i%2==0)|(i%8==1), (i%2==1)&~free, free],1)
    P.assign_states(prep.obs_info,member)
    names=['dark','light',P.UNASSIGNED]
    bundle=P.PrepBundle(prep,{'spacegroup':'P 1','d_min':0.9,'gain':1.0,'radii':[7,9,11]},names,0.1)
    monkeypatch.setattr(P,'load_prep',lambda *a,**k: bundle)
    for key,value in dict(d_model=16,inner_points=32,k_coarse=15,m_fine=65).items():
        monkeypatch.setitem(P.DEFAULTS,key,value)
    run=tmp_path/'run'
    train.main(['x.stream','-o',str(run),'--device','cpu','--steps','8','--seed','17'])
    updates=json.loads((run/'training_summary.json').read_text())['updates_per_state']
    assert sum(updates)==8 and updates[2]==2 and updates[0]==updates[1]==3
    ck=torch.load(run/'best.pt',weights_only=False)
    assert ck['splits']==names and len(ck['wilson_surface']['coef'])==3
    wanted={f'merged_{n}{half}.mtz' for n in ('dark','light') for half in ('','_half1','_half2')}
    assert {p.name for p in run.glob('*.mtz')}==wanted
    assert set(json.loads((run/'merged.metrics.json').read_text()))=={'dark','light'}
    out=capsys.readouterr().out
    # the crystals of both states are merged in each, held once
    assert 'merge [dark]: 25 crystals' in out and 'merge [light]: 10 crystals' in out
    # torchsx.merge lays its -o directory out as torchsx.train does its run directory
    merge_nn.main([str(run/'best.pt'),'x.stream','-o',str(tmp_path/'again'),'--device','cpu'])
    assert {p.name for p in (tmp_path/'again').glob('*.mtz')}==wanted
    assert set(json.loads((tmp_path/'again'/'merged.metrics.json').read_text()))=={'dark','light'}
    assert not list(tmp_path.glob('again*.*'))


@pytest.mark.parametrize('module,prefix', [(train, ['x.stream']), (merge_nn, ['ck.pt', 'x.stream'])])
def test_out_is_a_directory_in_both_commands(tmp_path, module, prefix):
    parse = lambda out: module._build_parser().parse_args(prefix + ['-o', out])
    for given in (str(tmp_path / 'out'), str(tmp_path / 'out') + '/'):
        out = parse(given).out
        assert out == P.OutputDir(tmp_path / 'out')
        assert out.merged_mtz() == tmp_path / 'out' / 'merged.mtz'
        assert out.merged_mtz('light', 2) == tmp_path / 'out' / 'merged_light_half2.mtz'
        assert out.merge_metrics == tmp_path / 'out' / 'merged.metrics.json'
    # a file name, as -o of torchsx.merge used to take, is refused rather than made a directory
    with pytest.raises(SystemExit):
        parse(str(tmp_path / 'merged.mtz'))
    (tmp_path / 'file').write_text('')
    with pytest.raises(SystemExit):
        parse(str(tmp_path / 'file'))
    assert not (tmp_path / 'merged.mtz').exists()


def test_research_options_parse_but_stay_out_of_help():
    parser = train._build_parser()
    hidden = {'--noise-lr-mult': '10', '--context-folds': '3', '--d-model': '64',
              '--eval-every': '50', '--heldout-stream': 'h.stream', '--outlier-frac': '0.01',
              '--ctx-layers': '4', '--query-layers': '0', '--tether-weight': '2'}
    flags = ['--refine-geometry']
    text = parser.format_help()
    assert not [o for o in hidden if o in text]
    assert not [o for o in flags if o in text]
    a = parser.parse_args(['x.stream', '-o', 'run', *(t for o, v in hidden.items() for t in (o, v)), *flags])
    assert (a.noise_lr_mult, a.context_folds, a.d_model, a.eval_every, a.heldout_stream,
            a.outlier_frac) == (10.0, 3, 64, 50, Path('h.stream'), 0.01)
    assert (a.ctx_layers, a.query_layers, a.refine_geometry) == (4, 0, True)
    assert a.tether_weight == 2.0 and a.tether is None
    assert parser.parse_args(['x.stream', '-o', 'run', '--tether', 'gauge']).tether == ('gauge',)
    assert parser.parse_args(['x.stream', '-o', 'run', '--tether', 'none']).tether == ()
    # the options of a new model default to None: --resume asks only whether one was given
    plain = parser.parse_args(['x.stream', '-o', 'run'])
    assert all(getattr(plain, dest) is None for dest in train.MODEL_FLAGS)
    assert plain.tether_weight is None and plain.resume is None
    assert parser.parse_args(['x.stream', '-o', 'run', '--no-refine-geometry']).refine_geometry is False
    assert parser.parse_args(['x.stream', '-o', 'run']).steps == 400


@pytest.mark.parametrize('option,value', [('--miss-frac', '1'), ('--outlier-frac', '-0.1'), ('--noise-terms', 'C'),
                                          ('--tether', 'gauge,wobble'), ('--tether-weight', '0')])
def test_out_of_range_training_options_fail_at_parsing(option, value, capsys):
    with pytest.raises(SystemExit):
        train._build_parser().parse_args(['x.stream', '-o', 'run', option, value])
    assert value in capsys.readouterr().err


@pytest.mark.parametrize('module', [train,merge_nn])
@pytest.mark.parametrize('option,value', [('--gain','garbage'),('--prior','none'),('--scatter-family','mixture'),('--calib-degree','9,9')])
def test_invalid_or_removed_options_fail_before_loading(module,option,value,capsys):
    prefix = [] if module is train else ['model.pt']
    with pytest.raises(SystemExit):
        module.main(prefix + ['missing.stream','-o','run',option,value])
    error = capsys.readouterr().err
    assert value in error
    if option == '--gain':
        for valid in ('auto','trust_input','calibrate','positive finite'):
            assert valid in error
    if option == '--prior':
        assert 'wilson' in error


def test_custom_split_matches_source_images(stream_file,tmp_path):
    labels = tmp_path/'custom.split'
    labels.write_text('/raw/a.h5 //5 dark\n/raw/b.h5 //8 light\n')
    args = _DataArgs(stream=[stream_file],split_file=labels,int_radius=None,gain='trust_input')
    bundle=P.load_prep(args,verbose=False)
    assert bundle.split_names == ['dark','light']
    assert set(bundle.prep.obs_info.delay_bin_idx.tolist()) == {0,1}


def test_cache_moves_with_inputs_and_rejects_changed_content(stream_file,tmp_path,monkeypatch):
    cache=tmp_path/'prepared'
    args=_DataArgs(stream=[stream_file],int_radius=None,gain=None,cache_prep=cache)
    built=P.load_prep(args,verbose=False)
    moved=tmp_path/'moved';moved.mkdir()
    source=moved/stream_file.name;shutil.copyfile(stream_file,source)
    relocated=moved/'prepared';shutil.copytree(cache,relocated)
    args.stream,args.cache_prep=[source],relocated
    monkeypatch.setattr('torchsx.merging.prepare_store.StoreBuilder.add',lambda *a,**k: pytest.fail('cache hit reparsed observations'))
    loaded=P.load_prep(args,recipe_defaults=built.recipe,verbose=False)
    assert torch.equal(loaded.prep.materialize().I_obs,built.prep.materialize().I_obs)
    source.write_text(source.read_text()+'\n# changed input\n')
    with pytest.raises(SystemExit,match='different settings'):
        P.load_prep(args,verbose=False)


def test_defaults_and_old_checkpoint_likelihood(tmp_path):
    prep,params,*_=_synthetic(n_hkl=20,n_xtal=40,per=10)
    bundle=P.PrepBundle(prep,{'spacegroup':'P 1'},[],0.125)
    args=train._build_parser().parse_args(['x.stream','-o',str(tmp_path),'--device','cpu'])
    host,_,scale,obj,S=P.build_stack(bundle,args,verbose=False)
    assert host is prep
    assert scale.heads.n_components==4
    assert obj.likelihood.bg_mean_offset==0.125
    assert S['prior']=='wilson'
    oldscale,oldobj,tr=_stack(prep,params,tmp_path)
    try:
        ck=torch.load(tr.save_best(),weights_only=False)
        _,_,rebuilt,oldlik,_=P.build_stack(bundle,args,ckpt=ck,verbose=False)
        rebuilt.load_state_dict(ck['state_dict'])
        assert oldlik.likelihood.bg_mean_offset==0.0
    finally:
        tr.close()


@pytest.mark.parametrize('saved,requested,expected', [
    ('wilson',None,'wilson'), ('wilson','wilson','wilson'),
    ('none',None,SystemExit), ('none','wilson',SystemExit),
])
def test_checkpoint_prior_wilson_and_removed_flat_prior(tmp_path,saved,requested,expected):
    prep,_,*_=_synthetic(n_hkl=20,n_xtal=40,per=10)
    bundle=P.PrepBundle(prep,{'spacegroup':'P 1'},[],0.125)
    argv=['model.pt','x.stream','-o',str(tmp_path/'merged'),'--device','cpu']
    if requested is not None:
        argv+=['--prior',requested]
    args=merge_nn._build_parser().parse_args(argv)
    ck=_production_checkpoint(bundle,tmp_path)
    ck['posterior_grid']={'prior':saved}
    if expected is SystemExit:
        # A flat-prior checkpoint (#24) carries no Wilson surface: no override rescues it.
        with pytest.raises(SystemExit, match='--prior none'):
            P.build_stack(bundle,args,ckpt=ck,verbose=False)
        return
    _,_,_,_,settings=P.build_stack(bundle,args,ckpt=ck,verbose=False)
    assert settings['prior']==expected


def _production_checkpoint(bundle,tmp_path):
    """A checkpoint of the default model, written by the trainer."""
    from tests.test_cli_pipeline import _trainer_from_stack
    targs=train._build_parser().parse_args(['x.stream','-o',str(tmp_path),'--device','cpu'])
    tr=_trainer_from_stack(*P.build_stack(bundle,targs,verbose=False))
    try:
        return torch.load(tr.save_best(tmp_path/'model.pt'),weights_only=False)
    finally:
        tr.close()


def test_batches_are_balanced_and_allow_small_states():
    from torchsx.nn.train_amortized import CrystalIndex
    condition=torch.tensor([0,0,1,1,1,1])
    index=CrystalIndex(torch.arange(6).repeat_interleave(3),6,condition)
    tr=SimpleNamespace(step_i=0,n_conditions=2,train_crystals=torch.arange(6),condition=condition,
                       index=index,cfg=SimpleNamespace(seed=7,max_obs_per_batch=100))
    sizes=[]
    with pytest.warns(UserWarning, match='using all') as caught:
        for step in range(6):
            tr.step_i=step
            k,rows=train._batch(tr)
            assert k==step%2
            crystals=rows//3
            assert torch.all(condition[crystals]==k)
            sizes.append(len(rows))
    assert len(caught)==2  # Once per state, rather than once per update.
    assert sizes==[6,12,6,12,6,12]


@pytest.mark.parametrize('requested', [6, 9, 100])
def test_small_batch_respects_holdout_and_original_redundancy(requested):
    from torchsx.nn.train_amortized import CrystalIndex
    condition=torch.zeros(3, dtype=torch.long)
    index=CrystalIndex(torch.arange(3).repeat_interleave(3),3,condition)
    tr=SimpleNamespace(step_i=0,n_conditions=1,train_crystals=torch.tensor([0,1]),
                       condition=condition,index=index,prep=SimpleNamespace(n_valid=1),
                       cfg=SimpleNamespace(seed=7,max_obs_per_batch=min(requested,9),
                                           target_redundancy=requested))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _, rows=train._batch(tr)
    assert set(rows.tolist())==set(range(6))  # Crystal 2 is held out.
    assert len(caught)==int(requested>6)
    if caught:
        assert f'requested batch size of {requested:,}' in str(caught[0].message)


@pytest.mark.parametrize("merge_friedel", [True, False])
def test_joint_train_and_checkpoint_readout(tmp_path,monkeypatch,merge_friedel):
    prior='wilson'
    prep,_,*_=_synthetic(n_hkl=20,n_xtal=40,per=10,n_cond=2)
    bundle=P.PrepBundle(prep,{'spacegroup':'P 1','d_min':0.9,'gain':1.0,'radii':[7,9,11],'merge_friedel':merge_friedel},['dark','light'],0.1)
    monkeypatch.setattr(P,'load_prep',lambda *a,**k: bundle)
    for key,value in dict(d_model=16,inner_points=32,k_coarse=15,m_fine=65).items():
        monkeypatch.setitem(P.DEFAULTS,key,value)
    run=tmp_path/'run'
    train.main(['x.stream','-o',str(run),'--device','cpu','--steps','4','--seed','17',
                '--prior',prior])
    summary=json.loads((run/'training_summary.json').read_text())
    assert summary['updates_per_state']==[2,2]
    res=summary['resources']
    assert list(res['phases'])==['prepare','train','readout']
    assert all(p['seconds']>=0 and 'gpu_peak_allocated_gib' not in p for p in res['phases'].values())
    assert res['updates']['n']==4 and res['updates']['median_s']<=res['updates']['max_s']
    ck=torch.load(run/'best.pt',weights_only=False)
    assert ck['scatter']['n_components']==4
    assert ck['likelihood']['bg_mean_offset']==0.1
    assert ck['data']['training']['config']['seed']==17
    assert ck['average_last']==5  # updates of the run, not five per state
    assert (ck['wilson_surface'] is not None and len(ck['wilson_surface']['coef'])==2)
    assert ck['posterior_grid']['prior']==prior
    assert ck['data']['training']['config']['posterior_prior']==prior
    assert ck['data']['training']['readout']['prior']==prior
    assert all(r['prior']==prior for r in json.loads((run/'merged.metrics.json').read_text()).values())
    assert (run/'last.pt').exists()
    assert len(list(run.glob('*.mtz')))==6
    exported=[]
    original=P.write_mtz
    def capture(path,hkl,F,F_sd,**kwargs):
        exported.append((path,F.detach().cpu().numpy().copy(),F_sd.detach().cpu().numpy().copy(),kwargs['keep']))
        return original(path,hkl,F,F_sd,**kwargs)
    monkeypatch.setattr(P,'write_mtz',capture)
    merge_nn.main([str(run/'best.pt'),'x.stream','-o',str(tmp_path/'again'),'--device','cpu'])
    assert all(r['prior']==prior for r in json.loads((tmp_path/'again'/'merged.metrics.json').read_text()).values())
    assert list(json.loads((tmp_path/'again'/'merged.resources.json').read_text())['phases'])==['prepare','readout']
    assert len(exported)==6
    import gemmi
    for path,F,sd,keep in exported:
        mtz=gemmi.read_mtz_file(str(path))
        labels = ['F-obs'] if merge_friedel else ['F-obs(+)', 'F-obs(-)']
        assert set(labels) <= set(mtz.column_labels())
        trained=gemmi.read_mtz_file(str(run/path.name))
        a=np.concatenate([np.asarray(trained.column_with_label(label)) for label in labels])
        b=np.concatenate([np.asarray(mtz.column_with_label(label)) for label in labels])
        np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
        # Separate readout forms every per-reflection input from the same data
        # and takes the trained Wilson surface: it reproduces training's merge.
        np.testing.assert_allclose(a[np.isfinite(a)], b[np.isfinite(b)], rtol=1e-4, atol=1e-6)
        np.testing.assert_array_equal(np.sort(b[np.isfinite(b)]), np.sort(F[keep]))
        # Sorting survives ASU reordering and checks the actual per-merge sigma values.
        sigmas=np.concatenate([np.asarray(mtz.column_with_label(c))
                               for c in mtz.column_labels() if c.upper().startswith('SIG')])
        np.testing.assert_array_equal(np.sort(sigmas[np.isfinite(sigmas)]),np.sort(sd[keep]))
    assert not list(tmp_path.rglob('*pooled*'))
    assert not list(tmp_path.rglob('*.calibration.json'))


def test_separate_merge_exports_new_bins(tmp_path, monkeypatch):
    prep, params, *_ = _synthetic(n_hkl=20, n_xtal=24, per=10, n_cond=2)
    _, _, trainer = _stack(prep, params, tmp_path)
    trainer.split_names = ['dark', 'light']
    try:
        checkpoint = trainer.save_best(tmp_path / 'model.pt')
    finally:
        trainer.close()

    current, *_ = _synthetic(n_hkl=20, n_xtal=24, per=10, n_cond=3, seed=9)
    names = ['early', 'middle', 'late']
    bundle = P.PrepBundle(current, {'spacegroup': 'P 1'}, names, 0.1)
    monkeypatch.setattr(P, 'load_prep', lambda *a, **kw: bundle)
    monkeypatch.setitem(P.DEFAULTS, 'k_coarse', 15)
    monkeypatch.setitem(P.DEFAULTS, 'm_fine', 65)
    merge_nn.main([str(checkpoint), 'new.stream', '-o', str(tmp_path / 'rebinned'),
                   '--device', 'cpu'])

    metrics = json.loads((tmp_path / 'rebinned' / 'merged.metrics.json').read_text())
    assert set(metrics) == {'early', 'middle', 'late'}
    assert {p.name for p in (tmp_path / 'rebinned').glob('*.mtz')} == {
        f'merged_{name}{half}.mtz'
        for name in names for half in ('', '_half1', '_half2')
    }


def test_readout_grid_rebuilds_nodes_and_interpolation():
    from torchsx.nn.posterior_target import PosteriorMergeTarget
    target=PosteriorMergeTarget(torch.ones(4),k_coarse=7,m_fine=17,n_sigma=6)
    target.set_grid(15,65,24)
    reference=PosteriorMergeTarget(torch.ones(4),k_coarse=15,m_fine=65,n_sigma=24)
    for key in ('u_coarse','u_fine','_lo','_hi','_t'):
        assert torch.equal(getattr(target,key),getattr(reference,key)),key
    assert target.u_coarse.numel()==15 and target.u_fine.numel()==65


def test_split_half_stats_report_shells_and_quintiles():
    from torchsx.cli.merge_nn import _split_half_stats

    g = torch.Generator().manual_seed(0)
    n = 500
    truth = torch.rand(n, generator=g).double() * 100
    a = {"seen": torch.ones(n, dtype=torch.bool), "I0": truth + torch.randn(n, generator=g).double()}
    b = {"seen": torch.ones(n, dtype=torch.bool), "I0": truth + torch.randn(n, generator=g).double()}
    d = torch.linspace(1.5, 20.0, n)
    stats = _split_half_stats(a, b, d, rank=truth)
    assert len(stats["by_shell"]) == 10 and len(stats["by_quintile"]) == 5
    assert stats["by_shell"][0]["d_lo"] > stats["by_shell"][-1]["d_lo"]
    assert sum(q["n"] for q in stats["by_quintile"]) == n
    # the weakest quintile has the largest relative disagreement
    assert stats["by_quintile"][0]["r_split"] > stats["by_quintile"][-1]["r_split"]
    assert stats["cc_half"] > 0.99


def _two_state_bundle(monkeypatch):
    prep,_,*_=_synthetic(n_hkl=20,n_xtal=40,per=10,n_cond=2)
    bundle=P.PrepBundle(prep,{'spacegroup':'P 1','d_min':0.9,'gain':1.0,'radii':[7,9,11]},['dark','light'],0.1)
    monkeypatch.setattr(P,'load_prep',lambda *a,**k: bundle)
    for key,value in dict(d_model=16,inner_points=32,k_coarse=15,m_fine=65).items():
        monkeypatch.setitem(P.DEFAULTS,key,value)


def _validations(run):
    """Updates at which a run scored its validation crystals for best.pt, from its metrics."""
    records=[json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
    return [r['step'] for r in records if r.get('phase')=='heldout']


def test_validation_interval_does_not_grow_with_the_states(tmp_path,monkeypatch):
    _two_state_bundle(monkeypatch)
    run=tmp_path/'run'
    train.main(['x.stream','-o',str(run),'--device','cpu','--steps','6','--eval-every','2','--no-merge'])
    assert _validations(run)==[2,4,6]
    assert json.loads((run/'run.json').read_text())['training']['evaluate_every']==2


def test_resume_continues_from_a_checkpoint(tmp_path,monkeypatch):
    _two_state_bundle(monkeypatch)
    first,again,more=tmp_path/'first',tmp_path/'again',tmp_path/'more'
    train.main(['x.stream','-o',str(first),'--device','cpu','--steps','4','--seed','17','--miss-frac','0.1',
                '--tether-weight','2','--no-merge'])
    start=torch.load(first/'last.pt',weights_only=False)
    assert start['updates']==4

    # no update: the run holds the checkpoint's network, settings, seed and validation crystals
    train.main(['x.stream','-o',str(again),'--device','cpu','--resume',str(first/'last.pt'),'--steps','0',
                '--no-merge'])
    same=torch.load(again/'last.pt',weights_only=False)
    assert same['state_dict'].keys()==start['state_dict'].keys()
    for key,value in start['state_dict'].items():
        torch.testing.assert_close(same['state_dict'][key],value)
    for key in ('encoder','scale','scatter','likelihood','quadrature','splits','updates'):
        assert same[key]==start[key], key
    assert same['scale']['lam_tether']==2.0
    assert same['data']['training']['config']['seed']==17
    assert torch.equal(same['heldout_crystals'],start['heldout_crystals'])
    resumed=same['data']['training']['resumed_from']
    assert resumed=={'checkpoint':str((first/'last.pt').resolve()),'updates':4}

    # four more updates: counted on, and the starting network is the first candidate for best.pt
    train.main(['x.stream','-o',str(more),'--device','cpu','--resume',str(first/'last.pt'),'--steps','4',
                '--eval-every','2'])
    assert _validations(more)==[0,2,4]
    last,best=(torch.load(more/name,weights_only=False) for name in ('last.pt','best.pt'))
    assert last['updates']==8 and best['updates']==4+best['best_step']
    assert any(not torch.equal(last['state_dict'][k],v) for k,v in start['state_dict'].items())
    assert len(list(more.glob('*.mtz')))==6
    # and its checkpoint merges and resumes like any other
    merge_nn.main([str(more/'last.pt'),'x.stream','-o',str(tmp_path/'m'),'--device','cpu'])
    train.main(['x.stream','-o',str(tmp_path/'third'),'--device','cpu','--resume',str(more/'last.pt'),
                '--steps','1','--no-merge'])
    assert torch.load(tmp_path/'third'/'last.pt',weights_only=False)['updates']==9


def test_resume_refuses_the_options_of_a_new_model_and_warns_of_another_seed(tmp_path,monkeypatch):
    _two_state_bundle(monkeypatch)
    first=tmp_path/'first'
    train.main(['x.stream','-o',str(first),'--device','cpu','--steps','2','--seed','17','--no-merge'])
    resume=['x.stream','--device','cpu','--resume',str(first/'best.pt'),'--no-merge']
    for option in (['--d-model','32'],['--miss-frac','0.2'],['--tether','none'],['--pseudo-translation','off'],
                   ['--detector-noise','off'],['--no-refine-geometry']):
        with pytest.raises(SystemExit,match=option[0].replace('--no-','--')):
            train.main([*resume,'-o',str(tmp_path/'refused'),*option])
    assert not (tmp_path/'refused').exists()
    with pytest.raises(SystemExit,match='cannot read checkpoint'):
        train.main(['x.stream','-o',str(tmp_path/'none'),'--resume',str(tmp_path/'missing.pt')])
    with pytest.warns(UserWarning,match='validation crystals were training crystals'):
        train.main([*resume,'-o',str(tmp_path/'reseeded'),'--steps','0','--seed','3'])
    with warnings.catch_warnings():
        warnings.filterwarnings('error',message='.*validation crystals were training')
        train.main([*resume,'-o',str(tmp_path/'same'),'--steps','0'])


def test_resumed_batches_go_on_where_the_checkpoint_ended():
    from torchsx.nn.train_amortized import CrystalIndex
    condition=torch.tensor([0,1]).repeat(20)
    index=CrystalIndex(torch.arange(40).repeat_interleave(3),40,condition)
    def trainer(before):
        return SimpleNamespace(step_i=0,n_conditions=2,train_crystals=torch.arange(40),condition=condition,
                               index=index,updates_before=before,cfg=SimpleNamespace(seed=7,max_obs_per_batch=30))
    new,resumed=trainer(0),trainer(5)
    for step in range(4):
        k0,rows0=train._batch(new,step+5)
        k1,rows1=train._batch(resumed,step)
        assert k0==k1 and torch.equal(rows0,rows1)
    assert not torch.equal(train._batch(new,1)[1],train._batch(resumed,1)[1])


def test_the_store_next_to_a_resumed_checkpoint_is_reused(tmp_path):
    args=SimpleNamespace(ckpt=None,resume=tmp_path/'old'/'last.pt',out=P.OutputDir(tmp_path/'new'))
    assert P._default_cache(args)==tmp_path/'new'/'prepared'
    (tmp_path/'old'/'prepared').mkdir(parents=True)
    (tmp_path/'old'/'prepared'/'meta.json').write_text('{}')
    assert P._default_cache(args)==tmp_path/'old'/'prepared'
    assert P._default_cache(SimpleNamespace(resume=None,out=P.OutputDir(tmp_path/'new')))==tmp_path/'new'/'prepared'
    assert P._default_cache(SimpleNamespace(ckpt=tmp_path/'run'/'best.pt',out=P.OutputDir(tmp_path/'o')))==tmp_path/'run'/'prepared'
