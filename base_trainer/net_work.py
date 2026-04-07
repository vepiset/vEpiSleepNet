# -*-coding:utf-8-*-


import time
import os
from tqdm import tqdm
from base_trainer.model import ResnetBlock,BasicBlock
from base_trainer.metric import *
from base_trainer.dataietr import AlaskaDataIter
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from timm.loss.cross_entropy import LabelSmoothingCrossEntropy
from train_config import config as cfg
from utils.logger import logger
from base_trainer.transformer import Net
# from base_trainer.deepsleepnet import DeepSleepNet
# from base_trainer.seqsleepnet import SeqSleepNet
# from base_trainer.attnsleep import AttnSleep_38ch
# from base_trainer.mmasleepnet import MMASleepNet
#from base_trainer.sleeptransformer import SleepTransformer



#
# class_counts = [4573, 1984, 3162, 1698]
# weights = torch.tensor([1.0 / count for count in class_counts], dtype=torch.float32)
# weights = weights / weights.sum()  # 归一化

class Config:
    def __init__(self):
        self.nclass = 5
        
        # Transformer parameters
        self.frm_d_ff = 1024
        self.frm_num_blocks = 2
        self.frm_num_heads = 8
        self.frm_fc_dropout = 0.1
        self.frm_attention_dropout = 0.1
        
        self.seq_d_ff = 1024
        self.seq_num_blocks = 2
        self.seq_num_heads = 8
        self.seq_maxlen = 20
        self.seq_fc_dropout = 0.1
        self.seq_attention_dropout = 0.1
        
        self.frame_attention_size = 64
        self.fc_hidden_size = 1024
        self.fc_dropout = 0.1

class Train(object):

    def __init__(self,
                 train_df,
                 val_df,
                 fold):

        self.ddp = False

        if self.ddp:
            torch.distributed.init_process_group(backend="nccl")
            self.train_generator = AlaskaDataIter(train_df, training_flag=True, shuffle=False)
            self.train_ds = DataLoader(self.train_generator,
                                       cfg.TRAIN.batch_size,
                                       num_workers=cfg.TRAIN.process_num,
                                       sampler=DistributedSampler(self.train_generator,
                                                                  shuffle=True))

            self.val_generator = AlaskaDataIter(val_df, training_flag=False, shuffle=False)

            self.val_ds = DataLoader(self.val_generator,
                                     cfg.TRAIN.validatiojn_batch_size,
                                     num_workers=cfg.TRAIN.process_num,
                                     sampler=DistributedSampler(self.val_generator,
                                                                shuffle=False))
            local_rank = torch.distributed.get_rank()
            torch.cuda.set_device(local_rank)
            self.device = torch.device("cuda", local_rank)


        else:
            self.train_generator = AlaskaDataIter(train_df, training_flag=False, shuffle=False)
            self.train_ds = DataLoader(self.train_generator,
                                       cfg.TRAIN.batch_size,
                                       num_workers=cfg.TRAIN.process_num, shuffle=True)

            self.val_generator = AlaskaDataIter(val_df, training_flag=False, shuffle=False)

            self.val_ds = DataLoader(self.val_generator,
                                     cfg.TRAIN.validatiojn_batch_size,
                                     num_workers=cfg.TRAIN.process_num, shuffle=False)

            self.device = torch.device("cuda" if torch.cuda.is_available() else 'cpu')

        self.fold = fold

        self.init_lr = cfg.TRAIN.init_lr
        self.warup_step = cfg.TRAIN.warmup_step
        self.epochs = cfg.TRAIN.epoch
        self.batch_size = cfg.TRAIN.batch_size
        self.l2_regularization = cfg.TRAIN.weight_decay_factor
        self.early_stop = cfg.MODEL.early_stop
        self.accumulation_step = cfg.TRAIN.accumulation_batch_size // cfg.TRAIN.batch_size
        self.gradient_clip = cfg.TRAIN.gradient_clip
        self.is_base = cfg.is_base
        self.save_dir = cfg.MODEL.model_path
        self.fp16 = cfg.TRAIN.mix_precision
        self.config = Config()
        self.model = Net(self.config).to(self.device)
        channel_num = 0
        if self.is_base == 0:
            print("=====add video ======")
            channel_num = 128
        # self.model = ResnetBlock(block=BasicBlock, block_stride=[1,1,2,1,2,1,2,1], in_channel=23, out_channel=32).to(self.device)
        # self.model = MSA_CNN().to(self.device)
        self.load_weight()

        if 'Adamw' in cfg.TRAIN.opt:
            self.optimizer = torch.optim.AdamW(self.model.parameters(),
                                               lr=self.init_lr, eps=1.e-5,
                                               weight_decay=self.l2_regularization)
        else:
            self.optimizer = torch.optim.SGD(self.model.parameters(),
                                             lr=self.init_lr,
                                             momentum=0.9,
                                             weight_decay=self.l2_regularization)

        if self.ddp:
            self.model = torch.nn.parallel.DistributedDataParallel(self.model,
                                                                   device_ids=[local_rank],
                                                                   output_device=local_rank,
                                                                   find_unused_parameters=True)
        else:
            self.model = torch.nn.DataParallel(self.model)

        self.iter_num = 0

        if cfg.TRAIN.lr_scheduler == 'cos':
            logger.info('lr_scheduler.CosineAnnealingLR')
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer,
                                                                        self.epochs,
                                                                        eta_min=1.e-7)
        else:
            logger.info('lr_scheduler.ReduceLROnPlateau')
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer,
                                                                        mode='max',
                                                                        patience=5,
                                                                        min_lr=1e-7,
                                                                        factor=cfg.TRAIN.lr_scheduler_factor,
                                                                        verbose=True)

        self.criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)

        self.scaler = torch.cuda.amp.GradScaler()

    def custom_loop(self):

        def distributed_train_epoch(epoch_num):

            summary_loss = AverageMeter()
            rocauc_score = ROCAUCMeter()
            self.model.train()

            for images, label in self.train_ds:

                if epoch_num < 10:
                    # excute warm up in the first epochs
                    if self.warup_step > 0:
                        if self.iter_num < self.warup_step:
                            for param_group in self.optimizer.param_groups:
                                param_group['lr'] = self.iter_num / float(self.warup_step) * self.init_lr
                                lr = param_group['lr']

                            logger.info('warm up with learning rate: [%f]' % (lr))

                start = time.time()

                data = images.to(self.device).float()
                label = label.to(self.device)
                label = label.squeeze(dim=1)
                # age_feature = age_feature.to(self.device).float()
                #base_feature = base_feature.to(self.device).float()
                #video_feature = video_feature.to(self.device).float()


                batch_size = data.shape[0]

                with torch.cuda.amp.autocast(enabled=self.fp16):
                    predictions = self.model(data)
                    current_loss = self.criterion(predictions, label)

                summary_loss.update(current_loss.detach().item(), batch_size)
                rocauc_score.update(label, predictions)
                self.scaler.scale(current_loss).backward()

                if ((self.iter_num + 1) % self.accumulation_step) == 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.gradient_clip, norm_type=2)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()

                self.iter_num += 1
                time_cost_per_batch = time.time() - start

                images_per_sec = cfg.TRAIN.batch_size / time_cost_per_batch

                if self.iter_num % cfg.TRAIN.log_interval == 0:
                    log_message = '[fold %d], ' \
                                  'Train Step %d, ' \
                                  'summary_loss: %.6f, ' \
                                  'time: %.6f, ' \
                                  'speed %d images/persec' % (
                                      self.fold,
                                      self.iter_num,
                                      summary_loss.avg,
                                      time.time() - start,
                                      images_per_sec)
                    logger.info(log_message)

            return summary_loss, rocauc_score

        def distributed_test_epoch(epoch_num):

            rocauc_score = ROCAUCMeter()
            summary_loss = AverageMeter()
            self.model.eval()

            with torch.no_grad():
                for (images, labels) in tqdm(self.val_ds):
                    data = images.to(self.device).float()
                    labels = labels.to(self.device)
                    labels = labels.squeeze(dim=1)
                    # age_feature = age_feature.to(self.device).float()
                    #base_feature = base_feature.to(self.device).float()
                    #video_feature = video_feature.to(self.device).float()


                    batch_size = data.shape[0]

                    predictions = self.model(data)
                    current_loss = self.criterion(predictions, labels)

                    rocauc_score.update(labels, predictions)
                    summary_loss.update(current_loss.detach().item(), batch_size)

            return rocauc_score, summary_loss

        best_distance = 0.
        not_improvement = 0
        for epoch in range(self.epochs):

            for param_group in self.optimizer.param_groups:
                lr = param_group['lr']
            logger.info('learning rate: [%f]' % (lr))
            t = time.time()

            summary_loss, roc_auc_score = distributed_train_epoch(epoch)
            train_epoch_log_message = '[fold %d], ' \
                                      '[RESULT]: TRAIN. Epoch: %d,' \
                                      ' summary_loss: %.5f,' \
                                      ' time:%.5f' % (
                                          self.fold,
                                          epoch,
                                          summary_loss.avg,
                                          (time.time() - t))
            logger.info(train_epoch_log_message)
            roc_auc_score.report()

            if epoch % cfg.TRAIN.test_interval == 0:
                roc_auc_score, summary_loss = distributed_test_epoch(epoch)

                val_epoch_log_message = '[fold %d], ' \
                                        '[RESULT]: VAL. Epoch: %d,' \
                                        ' val_loss: %.5f,' \
                                        ' time:%.5f' % (
                                            self.fold,
                                            epoch,
                                            summary_loss.avg,
                                            (time.time() - t))
                logger.info(val_epoch_log_message)
                macro_f1 = roc_auc_score.report()

            if cfg.TRAIN.lr_scheduler == 'cos':
                self.scheduler.step()
            # else:
            #     self.scheduler.step(roc_auc_score.avg)

            # save model
            if not os.access(cfg.MODEL.model_path, os.F_OK):
                os.mkdir(cfg.MODEL.model_path)

            #### save the model every end of epoch
            current_model_saved_name = self.save_dir + '/fold%d_epoch_%d_maf1_%.6f_loss_%.6f.pth' % (self.fold,
                                                                                                           epoch,macro_f1,
                                                                                                           summary_loss.avg)

            logger.info('A model saved to %s' % current_model_saved_name)
            torch.save(self.model.module.state_dict(), current_model_saved_name)

            if macro_f1 < best_distance:
                best_distance = macro_f1
                logger.info(' best f1 value update as %.6f' % (best_distance))
                logger.info(' bestmodel update as %s' % (current_model_saved_name))
                not_improvement = 0

            else:
                not_improvement += 1

            if not_improvement >= self.early_stop:
                logger.info(' best metric score not improvement for %d, break' % (self.early_stop))
                break

            torch.cuda.empty_cache()

    def load_weight(self):
        if cfg.MODEL.pretrained_model is not None:
            state_dict = torch.load(cfg.MODEL.pretrained_model, map_location=self.device)
            self.model.load_state_dict(state_dict, strict=False)
