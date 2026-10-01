"""No test starts a child process: allowed spawn probes are stopped in the audit hook."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import test_recovery
from revision.recovery import (PLAN,read,command,validate_stage1_spawn,windows_argv,
    coordinator_guard,coordinate,inspect,create,files)
ROOT=Path(__file__).resolve().parents[2]

@unittest.skipUnless(os.name=='nt','Windows audit/path representation')
class WindowsLaunchTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup);self.root=Path(temporary.name)
        plan,_,_=test_recovery.RecoveryTests().fixture(self.root);job=plan['jobs'][1]
        self.cmd=command(job,read(self.root/'research/phase_d_preregistration.yaml'))
        guard_patch=patch('revision.recovery.validate_stage1_spawn',side_effect=lambda executable,args,cwd:validate_stage1_spawn(executable,args,cwd,root=self.root))
        guard_patch.start();self.addCleanup(guard_patch.stop)
    def validate(self,cmd=None,executable=None):
        return validate_stage1_spawn(executable,self.cmd if cmd is None else cmd,self.root,root=self.root)
    def test_real_windows_audit_serialization_validates_but_never_spawns(self):
        active=[True];seen=[]
        class NoSpawn(Exception):pass
        def stop(event,args):
            if active[0] and event=='subprocess.Popen':
                seen.append((args[0],type(args[1]).__name__))
                raise NoSpawn('Test blocks OS spawn after coordinator validation')
        try:
            with coordinator_guard():
                sys.addaudithook(stop)
                with self.assertRaises(NoSpawn):subprocess.run(self.cmd,cwd=self.root)
        finally:active[0]=False
        self.assertEqual(seen,[(None,'str')])
    def test_list_and_serialized_command(self):
        self.assertEqual(self.validate(),self.cmd)
        self.assertEqual(self.validate(subprocess.list2cmdline(self.cmd)),self.cmd)
    def test_absolute_relative_case_and_separators(self):
        for runner in [str(self.root/'scripts/run_experiment.py').upper().replace('\\','/'),r'scripts\.\run_experiment.py',r'scripts\..\scripts\run_experiment.py']:
            cmd=self.cmd.copy();cmd[2]=runner
            self.validate(cmd,executable=sys.executable.upper().replace('\\','/'))
    def test_quoted_windows_paths(self):
        cmd=self.cmd.copy();cmd[2]=str(self.root/'scripts/run_experiment.py')
        serialized=' '.join('"'+x+'"' for x in cmd)
        self.assertEqual(self.validate(serialized),cmd)
        tokens=[r'C:\Program Files\Python\python.exe','-B',r'C:\work space\scripts\run_experiment.py','stage1']
        self.assertEqual(windows_argv(subprocess.list2cmdline(tokens)),tokens)
    def test_stage2_unknown_flags_missing_B_and_shell_rejected(self):
        variants=[]
        cmd=self.cmd.copy();cmd[3]='stage2';variants.append(cmd)
        cmd=self.cmd.copy();cmd[1]='-c';variants.append(cmd)
        variants.append(self.cmd+['--unknown','x'])
        cmd=self.cmd.copy();cmd[4]='--unknown';variants.append(cmd)
        variants.append(self.cmd+['&&','echo','unsafe'])
        cmd=self.cmd.copy();cmd[2]='scripts/report_phase_d_stage2.py';variants.append(cmd)
        cmd=self.cmd.copy();cmd[0]='cmd.exe';variants.append(cmd)
        for cmd in variants:
            with self.subTest(cmd=cmd),self.assertRaises(PermissionError):self.validate(subprocess.list2cmdline(cmd))
        with self.assertRaises(PermissionError):self.validate(executable='cmd.exe')
    def test_target_and_unregistered_source_paths_rejected(self):
        for flag,value in [('--image-dir','D:/data/foody'),('--geometry-dir','D:/some_other_input')]:
            cmd=self.cmd.copy();cmd[cmd.index(flag)+1]=value
            with self.assertRaises(PermissionError):self.validate(cmd)
        cmd=self.cmd.copy();cmd[cmd.index('--image-dir')]='--target-csv'
        with self.assertRaises(PermissionError):self.validate(cmd)
    def test_wrong_executable_runner_duplicate_flags_rejected(self):
        cmd=self.cmd.copy();cmd[0]=str(self.root/'python.exe')
        with self.assertRaises(PermissionError):self.validate(cmd)
        cmd=self.cmd.copy();cmd[2]=str(self.root.parent/'scripts/run_experiment.py')
        with self.assertRaises(PermissionError):self.validate(cmd)
        cmd=self.cmd.copy();cmd[cmd.index('--seed')]='--config'
        with self.assertRaises(PermissionError):self.validate(cmd)
    def test_target_access_still_denied(self):
        with tempfile.TemporaryDirectory() as t:
            alias=Path(t)/'neutral.csv'
            with coordinator_guard([alias]):
                with self.assertRaises(PermissionError):alias.read_text()
                with self.assertRaises(PermissionError):(Path(t)/'foody.csv').read_text()

class PreSpawnStateTests(unittest.TestCase):
    def test_empty_blocked_attempt_preserved_and_classified(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);helper=test_recovery.RecoveryTests();plan,reg,cfg=helper.fixture(root)
            retry=root/plan['jobs'][1]['run_dir'];retry.mkdir()
            before=files(root/'results/original_104')
            def fail(*a,**kw):raise PermissionError('Synthetic pre-spawn block')
            with self.assertRaises(PermissionError):coordinate(root,plan,fail)
            self.assertEqual(files(retry),{})
            self.assertEqual(files(root/'results/original_104'),before)
            snapshots=[read(p) for p in (root/'results/recovery').glob('status_*.json')]
            self.assertTrue(any(x.get('classification')=='pre_spawn_blocked' for x in snapshots))
            create(root/'research/revision/recovery/windows_launch_fix/observation.json',{'classification':'pre_spawn_blocked','run_dir':plan['jobs'][1]['run_dir']})
            self.assertEqual(inspect(root,plan)[1]['status'],'pre_spawn_blocked')
            # Nonempty evidence always takes precedence over the historic pre-spawn classification.
            (retry/'partial.txt').write_text('preserve me')
            self.assertEqual(inspect(root,plan)[1]['status'],'interrupted_requires_new_attempt')
if __name__=='__main__':unittest.main()
