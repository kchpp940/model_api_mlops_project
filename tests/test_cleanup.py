import io
import os
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api_mlops_project.main import app
from api_mlops_project.paths import (
    UPLOADS_DIR,
    OUTPUTS_DIR,
    temp_upload_file,
    output_file,
    generate_output_filename,
    ensure_directories,
)

ensure_directories()

client = TestClient(app)


def test_temp_upload_cleanup_on_exception():
    print('=== Test 1: Temp upload file cleanup on exception ===')
    captured_path = None
    try:
        with temp_upload_file(suffix='.csv') as temp_path:
            captured_path = temp_path
            with open(temp_path, 'w') as f:
                f.write('vibration_x,vibration_y,vibration_z\n1.0,2.0,3.0')
            print(f'  Created temp file: {temp_path}')
            print(f'  Exists during context: {temp_path.exists()}')
            raise RuntimeError('Simulated failure during processing')
    except RuntimeError as e:
        print(f'  Caught exception: {e}')
    if captured_path:
        exists_after = captured_path.exists()
        print(f'  Exists after exception: {exists_after}')
        assert not exists_after, 'Temp file should be cleaned up after exception!'
        print('  ✓ Passed: temp file cleaned up')
    else:
        print('  ✗ Failed: no temp path captured')
    print()


def test_output_file_cleanup_on_exception():
    print('=== Test 2: Output file cleanup on exception ===')
    filename = generate_output_filename()
    captured_path = None
    try:
        with output_file(filename) as file_path:
            captured_path = file_path
            import pandas as pd
            df = pd.DataFrame({'vibration_x': [1.0, 2.0], 'vibration_y': [3.0, 4.0], 'vibration_z': [5.0, 6.0]})
            df.to_parquet(str(file_path), engine='pyarrow')
            print(f'  Created output file: {file_path}')
            print(f'  Exists during context: {file_path.exists()}')
            raise RuntimeError('Simulated failure after write but before commit')
    except RuntimeError as e:
        print(f'  Caught exception: {e}')
    if captured_path:
        exists_after = captured_path.exists()
        print(f'  Exists after exception: {exists_after}')
        assert not exists_after, 'Output file should be cleaned up after exception!'
        print('  ✓ Passed: output file cleaned up')
    else:
        print('  ✗ Failed: no output path captured')
    print()


def test_output_file_preserved_on_success():
    print('=== Test 3: Output file preserved on success ===')
    filename = generate_output_filename(prefix='success_test')
    captured_path = None
    try:
        with output_file(filename) as file_path:
            captured_path = file_path
            import pandas as pd
            df = pd.DataFrame({'vibration_x': [1.0], 'vibration_y': [2.0], 'vibration_z': [3.0]})
            df.to_parquet(str(file_path), engine='pyarrow')
            print(f'  Created output file: {file_path}')
        print(f'  Exists after normal exit: {captured_path.exists()}')
        assert captured_path.exists(), 'Output file should be preserved on success!'
        print('  ✓ Passed: output file preserved')
    finally:
        if captured_path and captured_path.exists():
            captured_path.unlink()
            print(f'  Cleaned up test file')
    print()


def test_no_orphan_files():
    print('=== Test 4: No orphan files left ===')
    upload_files = list(UPLOADS_DIR.glob('temp_*'))
    output_files = list(OUTPUTS_DIR.glob('*test*'))
    print(f'  Temp files in uploads: {len(upload_files)}')
    print(f'  Test files in outputs: {len(output_files)}')
    assert len(upload_files) == 0, 'No temp files should remain in uploads!'
    assert len(output_files) == 0, 'No test files should remain in outputs!'
    print('  ✓ Passed: no orphan files')
    print()


if __name__ == '__main__':
    print('Running failure scenario tests...')
    print()
    try:
        test_temp_upload_cleanup_on_exception()
        test_output_file_cleanup_on_exception()
        test_output_file_preserved_on_success()
        test_no_orphan_files()
        print('All tests passed! ✓')
    except AssertionError as e:
        print(f'Test failed: {e}')
        sys.exit(1)
