import pytest
import sys
import argparse
from unittest.mock import patch, MagicMock
from pathlib import Path
import numpy as np
import torch

import evaluate

def test_s0_resolves_to_real_0():
    with patch('sys.argv', ['evaluate.py', '--checkpoint', 'dummy.pt', '--on-threshold', '50', '--condition', 'S0', '--disturbance-realisation', '9', '--training-mode', 'augmented', '--data-dir', 'data/disturbed']):
        with patch('evaluate.os.path.exists') as mock_exists, \
             patch('torch.load'), \
             patch('torch.cuda.is_available', return_value=False), \
             patch('evaluate.open', create=True), \
             patch('json.load', return_value={'y_mean': 0, 'y_std': 1}), \
             patch('evaluate.NILMDataset'), \
             patch('evaluate.DataLoader', return_value=[(torch.zeros((2, 599)), torch.zeros(2))]), \
             patch('evaluate.Seq2Point'), \
             patch('pathlib.Path.exists') as mock_path_exists:
            
            mock_exists.return_value = True
            
            checked_paths = []
            def mock_exists_method(self):
                checked_paths.append(self.name)
                if 'training_log' in self.name: return False
                return True
            
            with patch.object(Path, 'exists', new=mock_exists_method):
                with patch('evaluate.time.time'), \
                     patch('numpy.load', return_value=np.zeros(2)), \
                     patch('numpy.concatenate', return_value=np.zeros(2)), \
                     patch('evaluate.log_result') as mock_log:
                    
                    evaluate.main()
            
            assert any('S0_real_0' in p for p in checked_paths), "Should check for S0_real_0"
            assert not any('S0_real_9' in p for p in checked_paths), "Should NOT check for S0_real_9"
            
            assert mock_log.called
            logged_dict = mock_log.call_args[0][0]
            assert logged_dict['physical_data_realisation'] == 0
            assert logged_dict['requested_evaluation_realisation'] == 9
            assert logged_dict['data_is_canonical'] == True

def test_s1_resolves_to_requested():
    with patch('sys.argv', ['evaluate.py', '--checkpoint', 'dummy.pt', '--on-threshold', '50', '--condition', 'S1', '--disturbance-realisation', '1', '--training-mode', 'augmented', '--data-dir', 'data/disturbed']):
        with patch('evaluate.os.path.exists', return_value=True), \
             patch('torch.load'), \
             patch('torch.cuda.is_available', return_value=False), \
             patch('evaluate.open', create=True), \
             patch('json.load', return_value={'y_mean': 0, 'y_std': 1}), \
             patch('evaluate.NILMDataset'), \
             patch('evaluate.DataLoader', return_value=[(torch.zeros((2, 599)), torch.zeros(2))]), \
             patch('evaluate.Seq2Point'):
            
            checked_paths = []
            def mock_exists_method(self):
                checked_paths.append(self.name)
                if 'training_log' in self.name: return False
                return True
            
            with patch.object(Path, 'exists', new=mock_exists_method):
                with patch('evaluate.time.time'), \
                     patch('numpy.load', return_value=np.zeros(2)), \
                     patch('numpy.concatenate', return_value=np.zeros(2)), \
                     patch('evaluate.log_result') as mock_log:
                    
                    evaluate.main()
            
            assert any('S1_real_1' in p for p in checked_paths), "Should check for S1_real_1"
            
            assert mock_log.called
            logged_dict = mock_log.call_args[0][0]
            assert logged_dict['physical_data_realisation'] == 1
            assert logged_dict['requested_evaluation_realisation'] == 1
            assert logged_dict['data_is_canonical'] == False

def test_missing_disturbed_dataset_stops():
    with patch('sys.argv', ['evaluate.py', '--checkpoint', 'dummy.pt', '--on-threshold', '50', '--condition', 'S1', '--disturbance-realisation', '9', '--training-mode', 'augmented', '--data-dir', 'data/disturbed']):
        with patch('evaluate.os.path.exists', return_value=True), \
             patch('torch.load'), \
             patch('torch.cuda.is_available', return_value=False), \
             patch('evaluate.open', create=True), \
             patch('json.load', return_value={'y_mean': 0, 'y_std': 1}):
            
            def mock_exists_method(self):
                if 'params_' in self.name: return True
                return False 
                
            with patch.object(Path, 'exists', new=mock_exists_method), \
                 patch('builtins.print') as mock_print:
                
                with pytest.raises(SystemExit) as e:
                    evaluate.main()
                    
                assert e.value.code == 1
                printed_text = " ".join([call.args[0] for call in mock_print.call_args_list])
                assert "TODO: missing disturbed dataset for S1 realisation 9" in printed_text

