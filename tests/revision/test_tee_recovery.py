import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
import test_recovery
from revision.recovery import PLAN,sha,create,read,files,effective_plan,inspect,coordinate
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('runner_tee_fixture',ROOT/'scripts/run_experiment.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
Tee=runner.Tee

class TeeTests(unittest.TestCase):
    def test_transformers_style_stdout_non_tty_and_capture(self):
        console=io.StringIO();log=io.StringIO()
        def mocked_loading_report():
            mode='color' if sys.stdout.isatty() else 'plain'
            print(mode);return mode
        with contextlib.redirect_stdout(Tee(console,log)):
            self.assertEqual(mocked_loading_report(),'plain')
        self.assertEqual(console.getvalue(),'plain\n');self.assertEqual(log.getvalue(),console.getvalue())
    def test_tty_and_normal_attribute_delegation(self):
        class Console(io.StringIO):
            encoding='utf-8';errors='replace';name='mock-console'
            def isatty(self):return True
            def fileno(self):return 42
        primary=Console();log=io.StringIO();tee=Tee(primary,log)
        self.assertTrue(tee.isatty());self.assertEqual(tee.fileno(),42)
        self.assertEqual((tee.encoding,tee.errors,tee.name),('utf-8','replace','mock-console'))
        self.assertTrue(tee.writable());self.assertFalse(tee.closed)
    def test_missing_and_failing_isatty_fall_back_false(self):
        class NoTTY:
            def write(self,s):return len(s)
            def flush(self):pass
        self.assertFalse(Tee(NoTTY()).isatty())
        for error in (OSError,ValueError,TypeError):
            class Broken(NoTTY):
                def isatty(self):raise error('synthetic unavailable terminal')
            self.assertFalse(Tee(Broken()).isatty())
        closed=io.StringIO();closed.close();self.assertFalse(Tee(closed).isatty())
    def test_fileno_unsupported_is_delegated_not_fabricated(self):
        tee=Tee(io.StringIO())
        with self.assertRaises(io.UnsupportedOperation):tee.fileno()
        self.assertIsNone(tee.encoding)
    def test_write_return_flush_and_stderr_capture(self):
        class Stream(io.StringIO):
            def __init__(self):super().__init__();self.flushes=0
            def flush(self):self.flushes+=1;super().flush()
        a=Stream();b=Stream();tee=Tee(a,b)
        self.assertEqual(tee.write('hello'),5);tee.flush()
        self.assertEqual((a.flushes,b.flushes),(2,2))
        with contextlib.redirect_stderr(tee):print('warning',file=sys.stderr)
        self.assertEqual(a.getvalue(),b.getvalue());self.assertIn('warning',b.getvalue())
    def test_write_errors_not_hidden(self):
        closed=io.StringIO();closed.close()
        with self.assertRaises(ValueError):Tee(closed,io.StringIO()).write('x')

class AttemptExtensionTests(unittest.TestCase):
    def test_failed_attempt_preserved_and_new_retry_not_warm_resumed(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);helper=test_recovery.RecoveryTests();base,reg,cfg=helper.fixture(root)
            original=base['jobs'][1]['run_dir'];failed=root/original;failed.mkdir();(failed/'stderr.log').write_text('synthetic isatty initialization failure')
            prior_hash=sha(root/PLAN);old=files(failed)
            extension={'base_plan_sha256':prior_hash,'preserved_runs':[{'run_dir':original,'artifacts':old}],'retry':{'job_key':'V1_105','retry_of':original,'run_dir':original+'_retry-2','initial_epoch':0,'checkpoint_loaded':False}}
            extpath=root/'research/revision/recovery/tee_fix/attempt_extension.json';create(extpath,extension)
            plan=effective_plan(root,base);job=plan['jobs'][1]
            self.assertEqual(inspect(root,base)[1]['status'],'retry_planned')
            self.assertEqual(job['retry_of'],original);self.assertFalse((root/job['run_dir']).exists())
            calls=[]
            def execute(cmd,**kw):
                calls.append(cmd);self.assertEqual(cmd[3],'stage1')
                helper.finish(root,job,reg,cfg)
                p=root/job['run_dir']/'recovery_provenance.json';v=read(p);v['attempt_extension_sha256']=sha(extpath);p.write_text(__import__('json').dumps(v))
                return __import__('types').SimpleNamespace(returncode=0)
            result=coordinate(root,base,execute)
            self.assertEqual(len(calls),1);self.assertIn(Path(job['run_dir']).name,calls[0])
            self.assertEqual(result['attempt_extension_sha256'],sha(extpath))
            self.assertEqual(files(failed),old);self.assertEqual(sha(root/PLAN),prior_hash)
    def test_preserved_failed_artifact_tampering_blocks(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);base,_,_=test_recovery.RecoveryTests().fixture(root)
            failed=root/'results/failure';failed.mkdir();(failed/'log').write_text('original')
            create(root/'research/revision/recovery/tee_fix/attempt_extension.json',{'base_plan_sha256':sha(root/PLAN),'preserved_runs':[{'run_dir':'results/failure','artifacts':files(failed)}],'retry':{}})
            (failed/'log').write_text('tampered')
            with self.assertRaises(ValueError):effective_plan(root,base)
if __name__=='__main__':unittest.main()
