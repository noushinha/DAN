import os.path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers, Model
from config import *
import random
from utils.UnsupervisedDataLoaderFeatureExtraction import *
from utils.utilities import *
from utils.loss import lossClass, point_wise_l2, MK_MMD2
import pandas as pd
import string
import shutil
import GPUtil

SEED = 42
tf.config.experimental.enable_op_determinism()
tf.random.set_seed(SEED)

# Set CUDA_DEVICE_ORDER so the IDs assigned by CUDA match those from nvidia-smi
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

# Get the first available GPU
# DEVICE_ID_LIST = GPUtil.getFirstAvailable()
# DEVICE_ID = DEVICE_ID_LIST[0]  # grab first element from list
#
# # Set CUDA_VISIBLE_DEVICES to mask out all other GPUs than the first available device id
# os.environ["CUDA_VISIBLE_DEVICES"] = str(DEVICE_ID)

# Since all other GPUs are masked out, the first available GPU will now be identified as GPU:0
device = '/gpu:0'
# print('Device ID (unmasked): ' + str(DEVICE_ID))
# print('Device ID (masked): ' + str(0))

jobID = ''.join(random.choice(string.ascii_uppercase + string.digits) for ii in range(16))
if 'SLURM_JOB_ID' in os.environ:
    jobID = os.environ['SLURM_JOB_ID']

resDir = os.path.join(log_dir, f"{jobID}")
if not os.path.exists(resDir):
    os.mkdir(resDir)

shutil.copyfile(os.path.join(ROOT_DIR, "DANTape.py"), os.path.join(resDir, "DANTape.txt"))
shutil.copyfile(os.path.join(ROOT_DIR, "utils/UnsupervisedDataLoaderFeatureExtraction.py"), os.path.join(resDir, "DataLoader.txt"))
shutil.copyfile(os.path.join(ROOT_DIR, "config.py"), os.path.join(resDir, "config.txt"))
shutil.copyfile(os.path.join(ROOT_DIR, "utils/loss.py"), os.path.join(resDir, "loss.txt"))

sourceTrainMeta = np.load(os.path.join(source_meta_dir, "source_train_meta.npy"), mmap_mode='r+')
targetTrainMeta = np.load(os.path.join(target_meta_dir, "target_train_meta.npy"), mmap_mode='r+')
sourceTestMeta = np.load(os.path.join(source_meta_dir, "source_test_meta.npy"), mmap_mode='r+')
targetTestMeta = np.load(os.path.join(target_meta_dir, "target_test_meta.npy"), mmap_mode='r+')
sourceTrainMeta = sourceTrainMeta[0: len(targetTrainMeta)]
if config_dict['num_samples'] != 0:
    sourceTrainMeta = sourceTrainMeta[0: config_dict['num_samples']]
    targetTrainMeta = targetTrainMeta[0: config_dict['num_samples']]
    # sourceTestMeta = sourceTestMeta[0: config_dict['num_samples']]
    # targetTestMeta = targetTestMeta[0: config_dict['num_samples']]

sourceTrainIdxOrg = np.where(np.isin(sourceTrainMeta[:, 4], source_molecule))[0]
targetTrainIdxOrg = sourceTrainIdxOrg
# targetTrainIdx = np.where(np.isin(targetTrainMeta[:, 4], target_molecule))[0]
sourceTestIdx = np.where(np.isin(sourceTestMeta[:, 4], source_molecule))[0]
targetTestIdx = np.where(np.isin(targetTestMeta[:, 4], target_molecule))[0]


sourceTrainIdxOrgDF = pd.DataFrame(np.asarray(sourceTrainIdxOrg), columns=["train_indices"])
sourceTrainIdxOrgDF.to_csv(os.path.join(resDir, f"sourceTrainIdxOrg.csv"), index=False)

num_train_samples = int(np.round(len(sourceTrainIdxOrg) * (1 - config_dict['valid_prc'])))
num_valid_samples = int(np.round(len(sourceTrainIdxOrg) * config_dict['valid_prc']))

trSteps = int(num_train_samples / config_dict['batch_size_train'])
vlSteps = int(num_valid_samples / config_dict['batch_size_valid'])

empricalTotal = (trSteps * config_dict['batch_size_train']) + (vlSteps * config_dict['batch_size_valid'])

print(f"Number of SOURCE training samples: {trSteps * config_dict['batch_size_train']}")
print(f"Number of SOURCE validation samples: {vlSteps * config_dict['batch_size_valid']}")
print(f"Total number of SOURCE samples (Original): {len(sourceTrainIdxOrg)}")
print(f"Total number of SOURCE samples (Emprical): {empricalTotal}")
print(f"Total number of TARGET samples (Original): {len(targetTrainIdxOrg)}")
print(f"Number of SOURCE test samples: {len(sourceTestIdx)}")
print(f"Number of TARGET test samples: {len(targetTestIdx)}")
print(f"Result Directory: {resDir}")

if config_dict['inference']:
    tsGen = DataGenerator(sourceTestIdx, targetTestIdx, "test", config_dict['batch_size_test'], "")
    mode = "test"


def extract_layer_output(model, xinput, mode, layer_name="fc1", data_type="source", epoch_num=1):
    """
    this function extract the features of a specific layer and saves them as npy file
    xinput: the data that should pass forward to the model so the features be extracted
    layer_name: name of the layer from which we need the extraction, default is first layer
    for a complete list of layers see the model summary printed in deeport_output_{job_id}.out files
    """
    intermediate_layer_model = Model(inputs=model.inputs, outputs=model.get_layer(layer_name).output)
    intermediate_output = intermediate_layer_model.predict(xinput)
    if mode == "train":
        filename = str(mode) + "_" + str(layer_name) + "_Features_" + data_type + "_Epoch_" + str(epoch_num)
    else:
        filename = str(mode) + "_" + str(layer_name) + "_Features_" + data_type
    np.save(os.path.join(resDir, filename), intermediate_output)


def load_weights(model):
    model.load_weights(config_dict['checkpoint_mlp'])

    if config_dict['warm_start']:
        ws = [w * 0.5 + tf.random.normal(w.shape) for w in model.get_weights()]
        model.set_weights(ws)

    if config_dict['inference']:
        for l in model.layers:
            l.trainable = False
    return model


lossFunc = tf.keras.losses.Huber()
optimizer = tf.keras.optimizers.Adam(learning_rate=config_dict['initial_lr'], beta_1=.9, beta_2=.999, epsilon=1e-08, clipnorm=10)  # , weight_decay=0.0004
trainMAEMetric = tf.keras.metrics.MeanAbsoluteError()
valMAEMetric = tf.keras.metrics.MeanAbsoluteError()

model = models.Sequential()
model.add(layers.Input(shape=(48, 48, 48, 1), name="source_input", batch_size=config_dict['batch_size_train']))
model.add(layers.Flatten())
for lindx in range(0, config_dict['num_layers']):
    model.add(layers.Dense(units=config_dict['num_nodes'], kernel_initializer='random_normal', activation=layers.LeakyReLU(alpha=0.1), name=f"fc{lindx+1}"),)
model.add(layers.Dense(units=config_dict['output_dim'], activation="tanh", name=f"fc{lindx+2}"))
model.compile(optimizer=optimizer, metrics=['mae'])

if config_dict['inference']:
    model = load_weights(model)
model.summary()

@tf.function
def train_step(sTrainTomo, tTrainTomo, sTrainLabel, tTrainLabel):
    avg_lay = 0
    lossObj = lossClass()
    regularizationLoss = tf.constant(float(0.0), dtype=tf.float32)

    with tf.GradientTape(persistent=True) as tape:
        sTrainPrdLabel = model(sTrainTomo, training=True)
        tTrainPrdLabel = model(tTrainTomo, training=True)
        mseLoss = lossFunc(sTrainLabel, sTrainPrdLabel)
        # loss = point_wise_l2(sTrainLabel, sTrainPrdLabel)

        if config_dict['DomainAdaptationLoss']:
            sF = tf.reshape(sTrainTomo, [config_dict['batch_size_train'], np.prod(list(sTrainTomo.shape[1:4]))])
            tF = tf.reshape(tTrainTomo, [config_dict['batch_size_train'], np.prod(list(tTrainTomo.shape[1:4]))])

            for layer in range(1, config_dict['num_layers']+1):
                avg_lay += 1
                sF = model.layers[layer](sF)
                tF = model.layers[layer](tF)

                if config_dict['lossname'] == "MMD":
                    regularizationLoss += MK_MMD2(sF, tF)
                elif config_dict['lossname'] == "CORAL":
                    regularizationLoss += lossObj.coral(sF, tF)
                elif config_dict['lossname'] == "DARE-GRAM":
                    regularizationLoss += tf.cast(lossObj.dare_gram(sF, tF), dtype=tf.float32)
                elif config_dict['lossname'] == 'RSD':
                    regularizationLoss += lossObj.rsd(sF, tF)

            regularizationLoss = config_dict['lambda'] * (regularizationLoss / avg_lay)
            totalLoss = mseLoss + regularizationLoss

        if config_dict['DTLoss']:
            dtLoss = lossFunc(tTrainLabel, tTrainPrdLabel)
            totalLoss = totalLoss + dtLoss
        if config_dict['SSIMLoss']:
            ssimLoss = tf.reduce_mean(tf.image.ssim(sTrainTomo, tTrainTomo, 1.0))
            totalLoss = totalLoss + ssimLoss

    grads = tape.gradient(totalLoss, model.trainable_weights)
    optimizer.apply_gradients(zip(grads, model.trainable_weights))
    trainMAEMetric.update_state(sTrainLabel, sTrainPrdLabel)
    return totalLoss, mseLoss, regularizationLoss


@tf.function
def test_step(sValTomo, tValTomo, sValLabel, tValLabel):
    avg_lay = 0
    lossObj = lossClass()
    regularizationLoss = tf.constant(float(0.0), dtype=tf.float32)
    sValPrdLabel = model(sValTomo, training=False)
    tValPrdLabel = model(tValTomo, training=False)
    mseLoss = lossFunc(sValLabel, sValPrdLabel)
    # loss = point_wise_l2(sValLabel, sValPrdLabel)

    if config_dict['DomainAdaptationLoss']:
        sF = tf.reshape(sValTomo, [config_dict['batch_size_valid'], np.prod(list(sValTomo.shape[1:4]))])
        tF = tf.reshape(tValTomo, [config_dict['batch_size_valid'], np.prod(list(tValTomo.shape[1:4]))])

        for layer in range(1, config_dict['num_layers']+1):
            avg_lay += 1
            sF = model.layers[layer](sF)
            tF = model.layers[layer](tF)
            if config_dict['lossname'] == "MMD":
                regularizationLoss += MK_MMD2(sF, tF)
            elif config_dict['lossname'] == "CORAL":
                regularizationLoss += lossObj.coral(sF, tF)
            elif config_dict['lossname'] == "DARE-GRAM":
                regularizationLoss += tf.cast(lossObj.dare_gram(sF, tF), dtype=tf.float32)
            elif config_dict['lossname'] == 'RSD':
                regularizationLoss += lossObj.rsd(sF, tF)

        regularizationLoss = config_dict['lambda'] * (regularizationLoss / avg_lay)
        totalLoss = mseLoss + regularizationLoss

    if config_dict['DTLoss']:
        dtLoss = lossFunc(tValLabel, tValPrdLabel)
        totalLoss = totalLoss + dtLoss

    if config_dict['SSIMLoss']:
        ssimLoss = tf.reduce_mean(tf.image.ssim(sValTomo, tValTomo, 1.0))
        totalLoss = totalLoss + ssimLoss

    valMAEMetric.update_state(sValLabel, sValPrdLabel)

    return totalLoss, mseLoss, regularizationLoss


trainEpochLoss = []
valEpochLoss = []
trainHuberEpochLoss = []
valHuberEpochLoss = []
trainDAEpochLoss = []
valDAEpochLoss = []
if not config_dict['inference']:
    with tf.device(device):
        for epoch in range(config_dict['num_epochs']):
            print(f"******************** START Epoch {epoch + 1}/{config_dict['num_epochs']} ********************", flush=True)
            # data loading
            sourceTrainIdx = sourceTrainIdxOrg[0:empricalTotal].copy()
            random.shuffle(sourceTrainIdx)
            targetTrainIdx = sourceTrainIdx
            # targetTrainIdx = targetTrainIdxOrg[0:empricalTotal]
            # random.shuffle(targetTrainIdx)

            # Get the indexes for training and validation
            sourceValidIds = sourceTrainIdx[num_train_samples:]
            sourceTrainIds = sourceTrainIdx[0:num_train_samples]
            targetValidIds = targetTrainIdx[num_train_samples:]
            targetTrainIds = targetTrainIdx[0:num_train_samples]

            trGen = DataGenerator(sourceTrainIds, targetTrainIds, "train", config_dict['batch_size_train'], "")
            trGenSrc = DataGenerator(sourceTrainIds, sourceTrainIds, "train", config_dict['batch_size_train'], "source")
            trGenTgt = DataGenerator(targetTrainIds, targetTrainIds, "train", config_dict['batch_size_train'], "target")
            vlGen = DataGenerator(sourceValidIds, targetValidIds, "valid", config_dict["batch_size_valid"], "")
            if not config_dict['inference']:
                mode = "train"
                tsGen = DataGenerator(sourceTrainIds, targetTrainIds, "test", config_dict['batch_size_test'], "")
                tsGenSrc = DataGenerator(sourceTestIdx, sourceTestIdx, "test", config_dict['batch_size_test'], "source")
                tsGenTgt = DataGenerator(targetTestIdx, targetTestIdx, "test", config_dict['batch_size_test'], "target")
            else:
                mode = "test"
                tsGen = DataGenerator(sourceTestIdx, targetTestIdx, "test", config_dict['batch_size_test'], "")

            trainLoss = 0
            trainHuberLoss = 0
            trainDALoss = 0
            for i in range(trGen.max):
                trainBatchTomo, trainLabelBatch = trGen[i]
                totLoss, huberLoss, daLoss = train_step(trainBatchTomo["source_input"], trainBatchTomo["target_input"], trainLabelBatch['source_output'], trainLabelBatch['target_output'])
                trainLoss += totLoss.numpy()
                trainHuberLoss += huberLoss.numpy()
                trainDALoss += daLoss.numpy()
                if (i+1) % 100 == 0:
                    print(f"Training {i+1}/{trGen.max} ---> Total : {np.round(trainLoss/i, 4)}, Huber: {np.round(np.ravel(trainHuberLoss)[0]/i, 4)}, {config_dict['lossname']}: {np.round(np.ravel(trainDALoss)[0]/i, 4)}", flush=True)

            trainDAEpochLoss.append(float(np.ravel(trainDALoss)[0]/i))
            trainHuberEpochLoss.append(float(np.ravel(trainHuberLoss)[0]/i))
            trainEpochLoss.append(float(trainLoss/i))
            trainMAE = trainMAEMetric.result()
            print(f"Training Loss: {np.round(trainLoss/i, 4)}, Training Huber: {np.round(np.ravel(trainHuberLoss)[0]/i, 4)}, Training {config_dict['lossname']} Loss: {np.round(np.ravel(trainDALoss)[0]/i, 4)}, Training MAE {np.round(float(trainMAE), 4)}", flush=True)
            trainMAEMetric.reset_states()

            valLoss = 0
            valHuberLoss = 0
            valDALoss = 0
            for v in range(vlGen.max):
                valBatchTomo, valLabelBatch = vlGen[v]
                vltotloss, vlHuberLoss, vldaLoss = test_step(valBatchTomo["source_input"], valBatchTomo["target_input"], valLabelBatch['source_output'], valLabelBatch['target_output'])
                valLoss += vltotloss.numpy()
                valHuberLoss += vlHuberLoss.numpy()
                valDALoss += vldaLoss.numpy()
                if (v+1) % 50 == 0:
                    print(f"Validation {v+1}/{vlGen.max} ---> Total : {np.round(valLoss / v, 4)}, Huber: {np.round(np.ravel(valHuberLoss)[0]/i, 4)}, {config_dict['lossname']}: {np.round(np.ravel(valDALoss)[0] / v, 4)}", flush=True)
            valDAEpochLoss.append(float(np.ravel(valDALoss)[0]/v))
            valHuberEpochLoss.append(float(valHuberLoss / v))
            valEpochLoss.append(float(valLoss / v))
            valMAE = valMAEMetric.result()
            valMAEMetric.reset_states()

            print(f"Validation Loss: {np.round(valLoss/v, 4)}, Validation Huber: {np.round(np.ravel(valHuberLoss)[0]/i, 4)}, Validation {config_dict['lossname']} Loss: {np.round(np.ravel(valDALoss)[0]/v, 4)}, Validation MAE: {np.round(float(valMAE), 4)}", flush=True)

            if (epoch+1) % 10 == 0:
                checkpointFileName = f"weights_{config_dict['num_epochs']}_{config_dict['initial_lr']}_{jobID}.weights.keras"
                model.save_weights(os.path.join(resDir, checkpointFileName))
                if config_dict['save_features']:
                    sourceTrainIdxDF = pd.DataFrame(np.asarray(sourceTrainIdx), columns=["train_indices"])
                    sourceTrainIdxDF.to_csv(os.path.join(resDir, f"sourceTrainIdx_{str(epoch+1)}.csv"), index=False)
                    print(f"---------------Extracting Feature at the end of Epoch {epoch+1} ---------------")
                    for layer in model.layers:
                        if "flatten" not in layer.name and "fc5" not in layer.name:
                            extract_layer_output(model, trGenSrc, "train", layer.name, "source", epoch + 1)
                            extract_layer_output(model, trGenTgt, "train", layer.name, "target", epoch + 1)

            print(f"******************** END Epoch {epoch + 1}/{config_dict['num_epochs']} ********************", flush=True)

    trainEpochLoss = pd.DataFrame(trainEpochLoss, columns=['training_loss'])
    valEpochLoss = pd.DataFrame(valEpochLoss, columns=["validation_loss"])
    frames = [trainEpochLoss, valEpochLoss]
    trVLLoss = pd.concat(frames, axis=1, join="inner")
    trVLLoss.to_csv(os.path.join(resDir, f"training_validation_loss.csv"), index=False)

    trainHuberEpochLoss = pd.DataFrame(trainHuberEpochLoss, columns=['training_loss'])
    valHuberEpochLoss = pd.DataFrame(valHuberEpochLoss, columns=["validation_loss"])
    frames = [trainHuberEpochLoss, valHuberEpochLoss]
    trVLHuberLoss = pd.concat(frames, axis=1, join="inner")
    trVLHuberLoss.to_csv(os.path.join(resDir, f"training_validation_loss_Huber.csv"), index=False)

    trainDAEpochLoss = pd.DataFrame(trainDAEpochLoss, columns=['training_loss'])
    valDAEpochLoss = pd.DataFrame(valDAEpochLoss, columns=["validation_loss"])
    frames = [trainDAEpochLoss, valDAEpochLoss]
    trVLLossDA = pd.concat(frames, axis=1, join="inner")
    trVLLossDA.to_csv(os.path.join(resDir, f"training_validation_loss_DA.csv"), index=False)

checkpointFileName = f"weights_{config_dict['num_epochs']}_{config_dict['initial_lr']}_{jobID}.weights.keras"
model.save_weights(os.path.join(resDir, checkpointFileName))

sOrt = []
tOrt = []
sangles = {"sgtSixDOF": [], "spdSixDOF": [],
           "sgtRotMtrx": [], "spdRotMtrx": [],
           "sgtQuats": [], "spdQuats": []}
tangles = {"tgtSixDOF": [], "tpdSixDOF": [],
           "tgtRotMtrx": [], "tpdRotMtrx": [],
           "tgtQuats": [], "tpdQuats": []}

generator = tsGen
tIdx = generator.targetIdx

if config_dict['save_features']:
    for layer in model.layers:
        if "flatten" not in layer.name and "fc5" not in layer.name:
            extract_layer_output(model, tsGenSrc, "test", layer.name, "source")
            extract_layer_output(model, tsGenTgt, "test", layer.name, "target")

loopLength = generator.max
if config_dict['implementation']:
    loopLength = 10
print(f"Loop Length: {loopLength}")
for i in range(0, loopLength):
    tomo, label = generator[i]

    spdSixDOF = model.predict([tomo["source_input"]])
    spdRotMtrx = gram_schmit(spdSixDOF[0])
    spdQuats = rotation_matrix_to_quaternion(spdRotMtrx, scalar=True)

    sgtSixDOF = label['source_output']
    sgtRotMtrx = gram_schmit(label['source_output'][0])
    sgtQuats = rotation_matrix_to_quaternion(sgtRotMtrx, scalar=True)

    sRow = [sgtSixDOF.flatten(), spdSixDOF.flatten(),
            sgtRotMtrx.flatten(), spdRotMtrx.flatten(),
            sgtQuats.flatten(), spdQuats.flatten()]
    sOrt.append(sRow)

    tpdSixDOF = model.predict([tomo["target_input"]])
    tpdRotMtrx = gram_schmit(tpdSixDOF[0])
    tpdQuats = rotation_matrix_to_quaternion(tpdRotMtrx, scalar=True)
    tgtSixDOF = label['target_output']
    tgtRotMtrx = gram_schmit(label['target_output'][0])
    tgtQuats = rotation_matrix_to_quaternion(tgtRotMtrx, scalar=True)
    tRow = [tgtSixDOF.flatten(), tpdSixDOF.flatten(),
            tgtRotMtrx.flatten(), tpdRotMtrx.flatten(),
            tgtQuats.flatten(), tpdQuats.flatten()]
    tOrt.append(tRow)

sCols = list(sangles.keys())
sDf = pd.DataFrame(sOrt, columns=sCols)

tCols = list(tangles.keys())
tDf = pd.DataFrame(tOrt, columns=tCols)

for colname in sCols:
    header_name = colname[3]
    sDfSubset = pd.DataFrame(sDf[colname])
    row = sDfSubset.iloc[0][colname]
    col_list = [f"{header_name.lower()}{i + 1}" for i in range(len(row))]
    sDfSubset[col_list[0:len(row)]] = pd.DataFrame(sDfSubset[colname].tolist(), index=sDfSubset.index)
    sDfSubset = sDfSubset.drop(colname, axis=1)
    sMeta = generator.sourceMeta[tIdx, 0:5]
    sMetaSubset = pd.DataFrame(sMeta, columns=['tomo_idx', 'x', 'y', 'z', 'class'])
    frames = [sMetaSubset, sDfSubset]
    sDfSubset = pd.concat(frames, axis=1, join="inner")

    sDfSubset.to_csv(os.path.join(resDir, f"{mode}_source_{colname}_{jobID}.csv"), index=False)

for colname in tCols:
    header_name = colname[3]
    tDfSubset = pd.DataFrame(tDf[colname])
    row = tDfSubset.iloc[0][colname]
    col_list = [f"{header_name.lower()}{i + 1}" for i in range(len(row))]
    tDfSubset[col_list[0:len(row)]] = pd.DataFrame(tDfSubset[colname].tolist(), index=tDfSubset.index)
    tDfSubset = tDfSubset.drop(colname, axis=1)
    tMeta = generator.targetMeta[tIdx, 0:5]
    tMetaSubset = pd.DataFrame(tMeta, columns=['tomo_idx', 'x', 'y', 'z', 'class'])
    frames = [tMetaSubset, tDfSubset]
    tDfSubset = pd.concat(frames, axis=1, join="inner")

    tDfSubset.to_csv(os.path.join(resDir, f"{mode}_target_{colname}_{jobID}.csv"), index=False)

print(resDir)
