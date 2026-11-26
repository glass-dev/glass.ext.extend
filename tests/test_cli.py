"""Tests for the glass-extend runner. The plan builder is pure, so every path is
testable without spawning a subprocess."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from glass.ext.extend.cli import build_parser, build_plan, derive_output_dir, VALIDATION_FLAVOURS


def parse(*argv):
    return build_parser().parse_args(list(argv))


class TestPlan:
    def test_default_plan_is_produce_plus_corrected_validation(self):
        args = parse('--sim', 'data_gower/sim00230')
        plan = build_plan(args)
        names = [s for s, _ in plan]
        assert names == ['produce', 'validate[corrected]']

    def test_physics_flags_reach_producer(self):
        args = parse('--sim', 'data_gower/sim00230', '--nside', '512',
                     '--num-shells', '3', '--delta-chi', '400', '--shift', '1.0')
        cmd = dict(build_plan(args))['produce']
        for frag in ['--nside', '512', '--num-shells', '3', '--sim-dir', 'data_gower/sim00230']:
            assert frag in cmd

    def test_recipe_flags_reach_producer(self):
        # the runner passes the full recipe explicitly; the default is the paper recipe.
        default_cmd = dict(build_plan(parse('--sim', 'x')))['produce']
        assert default_cmd[default_cmd.index('--ladder-theory') + 1] == 'nonlinear'
        for flag in ['--ladder-pixwin', '--matter-cls-biaskz', '--no-matter-cls-total',
                     '--no-autocal']:
            assert flag in default_cmd
        assert default_cmd[default_cmd.index('--ladder-window-points') + 1] == '1001'
        args = parse('--sim', 'x', '--ladder-theory', 'linear', '--no-ladder-pixwin',
                     '--matter-cls', 'cdm', '--autocal', '--ladder-window-points', '0')
        cmd = dict(build_plan(args))['produce']
        assert cmd[cmd.index('--ladder-theory') + 1] == 'linear'
        assert cmd[cmd.index('--ladder-window-points') + 1] == '0'
        for flag in ['--no-ladder-pixwin', '--no-matter-cls-biaskz', '--no-matter-cls-total',
                     '--autocal']:
            assert flag in cmd

    def test_matter_cls_choices(self):
        # each choice passes both producer flags, so exactly one correction is on
        expected = {'biaskz': ('--matter-cls-biaskz', '--no-matter-cls-total'),
                    'total': ('--matter-cls-total', '--no-matter-cls-biaskz'),
                    'cdm': ('--no-matter-cls-biaskz', '--no-matter-cls-total')}
        for choice, flags in expected.items():
            cmd = dict(build_plan(parse('--sim', 'x', '--matter-cls', choice)))['produce']
            for flag in flags:
                assert flag in cmd
        with pytest.raises(SystemExit):
            parse('--sim', 'x', '--matter-cls', 'bogus')

    def test_corrected_flags_reach_validator(self):
        args = parse('--sim', 'x', '--validations', 'corrected')
        stage, cmd = build_plan(args)[-1]
        assert stage == 'validate[corrected]'
        assert '--corrected-theory' in cmd
        assert cmd[cmd.index('--tag') + 1] == 'corr'
        # the validator defaults to corrected, so uncorrected must opt out explicitly
        unc = dict(build_plan(parse('--sim', 'x', '--validations', 'uncorrected')))['validate[uncorrected]']
        assert '--no-corrected-theory' in unc

    def test_skip_produce_drops_produce_stage(self):
        args = parse('--sim', 'x', '--out', 'runs/existing', '--skip-produce')
        names = [s for s, _ in build_plan(args)]
        assert 'produce' not in names and len(names) == 1

    def test_validations_none(self):
        args = parse('--sim', 'x', '--validations', 'none')
        assert [s for s, _ in build_plan(args)] == ['produce']

    def test_unknown_flavour_exits(self):
        args = parse('--sim', 'x', '--validations', 'vibes')
        with pytest.raises(SystemExit):
            build_plan(args)

    def test_every_flavour_has_distinct_tag(self):
        tags = [t for _, t in VALIDATION_FLAVOURS.values()]
        assert len(tags) == len(set(tags))


class TestOutputDir:
    def test_explicit_out_wins(self):
        args = parse('--sim', 'x', '--out', 'runs/custom')
        assert derive_output_dir(args) == 'runs/custom'

    def test_auto_name_matches_producer_convention(self):
        # The output dir name always starts with the suite (the base N-body's
        # name).
        args = parse('--sim', 'data_gower/sim00230', '--tag', 'mytag')
        assert derive_output_dir(args) == \
            'production_runs/gowerstreet_grid_2048_dchi400_sh100_sim00230_mytag'


class TestMainExecution:
    def test_main_runs_plan_in_order(self, monkeypatch):
        import glass.ext.extend.cli as cli
        calls = []
        monkeypatch.setattr(cli.subprocess, 'call', lambda cmd: calls.append(cmd) or 0)
        rc = cli.main(['--sim', 'x', '--validations', 'corrected'])
        assert rc == 0
        assert len(calls) == 2                       # produce + one validation
        assert '-m' in calls[0] and 'glass.ext.extend.produce' in calls[0]
        assert 'glass.ext.extend.validate' in calls[1]

    def test_main_stops_on_stage_failure(self, monkeypatch):
        import glass.ext.extend.cli as cli
        calls = []
        monkeypatch.setattr(cli.subprocess, 'call',
                            lambda cmd: calls.append(cmd) or 3)   # every stage fails
        rc = cli.main(['--sim', 'x'])
        assert rc == 3
        assert len(calls) == 1                       # stopped after first failure
