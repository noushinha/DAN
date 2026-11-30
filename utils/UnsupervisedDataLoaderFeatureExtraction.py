import os
import random

import numpy as np
import tensorflow as tf
from config import *


class DataGenerator(tf.keras.utils.Sequence):
    def __init__(self, sourceIdx, targetIdx, mode, batch_size, save_feature_mode, **kwargs):
        super().__init__(**kwargs)
        self.sourceIdx = sourceIdx
        self.targetIdx = targetIdx
        self.meta = None

        assert (mode in ["train", "test", "valid"])
        self.mode = mode
        self.batchSize = batch_size
        self.patchSize = config_dict['patch_size']
        self.max = self.__len__()
        self.save_feature_mode = save_feature_mode
        self.n = 0
        self.load_meta()

    def __len__(self):
        return int(np.floor(len(self.targetIdx) / self.batchSize))

    # def __next__(self):
    #     if self.n >= self.max:
    #         self.n = 0
    #     result = self.__getitem__(self.n)
    #     self.n += 1
    #     return result

    def __getitem__(self, index):
        batchIndexes = self.targetIdx[index * self.batchSize:(index + 1) * self.batchSize]
        # if self.mode == "train":
        #     print(batchIndexes)
        if self.mode == "test":
            if self.save_feature_mode == "":
                xSource, xTarget, ySource, yTarget = self.__data_generation(batchIndexes)
                return {"source_input": xSource, "target_input": xTarget}, {"source_output": ySource, "target_output": yTarget}
            elif self.save_feature_mode == "source":
                xSource, _, ySource, _ = self.__data_generation(batchIndexes)
                return {"source_input": xSource, "target_input": xSource}, {"source_output": ySource, "target_output": ySource}
            elif self.save_feature_mode == "target":
                _, xTarget, _, yTarget = self.__data_generation(batchIndexes)
                return {"source_input": xTarget, "target_input": xTarget}, {"source_output": yTarget, "target_output": yTarget}
        elif self.mode == "valid":
            xSource, xTarget, ySource, yTarget = self.__data_generation(batchIndexes)
            return {"source_input": xSource, "target_input": xTarget}, {"source_output": ySource, "target_output": yTarget}
        else:
            if self.save_feature_mode == "":
                xSource, xTarget, ySource, yTarget = self.__data_generation(batchIndexes)
                return {"source_input": xSource, "target_input": xTarget}, {"source_output": ySource, "target_output": yTarget}
            elif self.save_feature_mode == "source":
                xSource, _, ySource, _ = self.__data_generation(batchIndexes)
                return {"source_input": xSource, "target_input": xSource}, {"source_output": ySource, "target_output": ySource}
            elif self.save_feature_mode == "target":
                _, xTarget, _, yTarget = self.__data_generation(batchIndexes)
                return {"source_input": xTarget, "target_input": xTarget},  {"source_output": yTarget, "target_output": yTarget}

    # def on_epoch_end(self):
    #     print("Hello We are shuffling ***********************************************")
    #     np.random.shuffle(self.sourceIdx)
    #     np.random.shuffle(self.targetIdx)

    def __data_generation(self, batchIndexes):
        cnt = 0
        sourceDataBatch = np.zeros((self.batchSize,
                                    self.patchSize,
                                    self.patchSize,
                                    self.patchSize, 1), dtype=np.float32)
        targetDataBatch = np.zeros((self.batchSize,
                                    self.patchSize,
                                    self.patchSize,
                                    self.patchSize, 1), dtype=np.float32)
        sourceLabelBatch = np.zeros((self.batchSize, config_dict['output_dim']), dtype=np.float32)
        targetLabelBatch = np.zeros((self.batchSize, config_dict['output_dim']), dtype=np.float32)
        fpath = "train"
        if self.mode == "test" and config_dict['inference']:
            fpath = "test"

        assert (len(batchIndexes) == self.batchSize)
        for i in batchIndexes:
            # fpath: train/test, xMeta[i, 4]: molecule, xMeta[i, 5]: tomo patch name
            sTomo = np.load(os.path.join(source_npy_dir, f"{fpath}/{self.sourceMeta[i, 4]}/{self.sourceMeta[i, 5]}"), mmap_mode='r', allow_pickle=True)
            sourceDataBatch[cnt, :, :, :, :] = np.expand_dims(sTomo, axis=len(sTomo.shape))

            tTomo = np.load(os.path.join(target_npy_dir, f"{fpath}/{self.targetMeta[i, 4]}/{self.targetMeta[i, 5]}"), mmap_mode='r', allow_pickle=True)
            targetDataBatch[cnt, :, :, :, :] = np.expand_dims(tTomo, axis=len(tTomo.shape))
            if not np.any(sTomo) or not np.any(tTomo):
                print("all zero data")
                exit()
            assert not np.any(np.isnan(sTomo))
            assert not np.any(np.isnan(tTomo))

            # if self.mode == "test" or self.mode == "valid":
            sourceLabelBatch[cnt] = self.sourceOrientation[i]
            targetLabelBatch[cnt] = self.targetOrientation[i]
            # else:
            #     sourceLabelBatch[cnt] = self.sourceOrientation[i]

            cnt += 1
        if self.mode == "test":
            if self.save_feature_mode == "":
                return sourceDataBatch, targetDataBatch, sourceLabelBatch, targetLabelBatch
            elif self.save_feature_mode == "source":
                return sourceDataBatch, sourceDataBatch, sourceLabelBatch, sourceLabelBatch
            elif self.save_feature_mode == "target":
                return targetDataBatch, targetDataBatch, targetLabelBatch, targetLabelBatch
        elif self.mode == "valid":
            # return targetDataBatch, sourceDataBatch, targetLabelBatch, sourceLabelBatch
            return sourceDataBatch, targetDataBatch, sourceLabelBatch, targetLabelBatch
        else:
            if self.save_feature_mode == "":
                return sourceDataBatch, targetDataBatch, sourceLabelBatch, targetLabelBatch
            elif self.save_feature_mode == "source":
                return sourceDataBatch, sourceDataBatch, sourceLabelBatch, sourceLabelBatch
            elif self.save_feature_mode == "target":
                return targetDataBatch, targetDataBatch, targetLabelBatch, targetLabelBatch
    def load_meta(self):
        fpath = "train"
        if self.mode == "test" and config_dict['inference']:
            fpath = "test"

        self.targetMeta = np.load(os.path.join(target_meta_dir, f"target_{fpath}_meta.npy"), mmap_mode='r+')
        self.sourceMeta = np.load(os.path.join(source_meta_dir, f"source_{fpath}_meta.npy"), mmap_mode='r+')
        self.targetOrientation = np.load(os.path.join(target_meta_dir, f"target_{fpath}_{config_dict['representation_space']}.npy"), mmap_mode='r+')
        self.sourceOrientation = np.load(os.path.join(source_meta_dir, f"source_{fpath}_{config_dict['representation_space']}.npy"), mmap_mode='r+')


