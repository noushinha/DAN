import os
import numpy as np
from pathlib import Path

ROOT_DIR = Path(__file__).parent
seed_num = 42
np.random.seed(seed_num)
base_dir = r'/scratch/htc/nhajarol/DAN/data/'

config_dict = {'num_layers': 4,
               'num_nodes': 128,
               'patch_size': 48,
               'batch_size_train': 32,
               'batch_size_valid': 32,
               'batch_size_test': 1,
               'valid_prc': .2,
               'test_prc': .1,
               'initial_lr': 0.0001,
               'num_epochs': 50,
               'output_dim': 6,  # number of target variables in domain classifier or regressor
               'num_classes': 2,
               'num_samples': 0,
               'representation_space': "6dof",  # 6dof or dc
               'DomainAdaptationLoss': True,
               'DTLoss': False,
               'SSIMLoss': False,
               'lambda': 0.5,
               'lossname': "CORAL",  # MMD, DARE-GRAM, RSD, CORAL
               'optname': "ADAM",  # ADAM, SGD
               'metricslist': ["mse", "mae"],
               'list_layers': [],  # "fc1", "fc2", "fc3", "fc4"
               'inference': True,
               'implementation': False,
               'on_target': False,
               'save_features': False,
               'save_filters': False,
               'warm_start': False,
               'checkpoint_mlp': "/scratch/htc/nhajarol/DAN/data/polnet_11658/logs/ProofOfConcept_New_CTF/CORAL_Train/weights_50_0.0001_6409234.weights.keras",
               'checkpoint_dan': "",
               'checkpoint_unet': None,
               'data_type': 'polnet_11658'}


config_dict['denselayer'] = np.repeat(config_dict['num_nodes'], config_dict['num_layers'])

source_npy_dir = '/scratch/htc/nhajarol/DeepOrt/data/empiar/11658/digital_twin/Clean/npy/source'
source_meta_dir = '/scratch/htc/nhajarol/DeepOrt/data/empiar/11658/digital_twin/Clean/meta'
target_npy_dir = '/scratch/htc/nhajarol/DeepOrt/data/empiar/11658/digital_twin/temtomo_CTF/npy/source'
target_meta_dir = '/scratch/htc/nhajarol/DeepOrt/data/empiar/11658/digital_twin/temtomo_CTF/meta_source_as_target'

log_dir = os.path.join(base_dir, f"{config_dict['data_type']}/logs")
source_molecule = "70S"
target_molecule = ["70S", "70S"]
class_list = {"70S": 0}
reverse_class_list = {0: "70S"}
curclass = 0

