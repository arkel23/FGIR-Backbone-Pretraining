import sys
import os.path as osp
from contextlib import suppress

import wandb
import torch
from timm.models import model_parameters

from .misc_utils import AverageMeter, compute_accuracy, print_eval_log
from .scaler import NativeScaler, dispatch_clip_grad
from .save_vis_images import save_samples
from .per_class_acc import calc_per_class_acc, calc_class_deviation


class Trainer():
    def __init__(self, args, model, criterion, optimizer, lr_scheduler,
                 train_loader, val_loader, test_loader):
        self.args = args
        self.criterion = criterion
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.model = model
        self.saved = False
        self.curr_iter = 0

        self.amp_autocast = torch.cuda.amp.autocast if args.fp16 else suppress
        self.loss_scaler = NativeScaler() if args.fp16 else None

    def train(self):
        val_acc = 0
        self.best_acc = 0
        self.best_epoch = 0
        self.class_deviation = 0
        self.ap_w = 0
        self.lr_scheduler.step(0)

        for epoch in range(self.args.epochs):
            self.epoch = epoch + 1

            train_acc, train_loss = self.train_epoch()

            if (self.epoch % self.args.eval_freq == 0) or (self.epoch == self.args.epochs):

                val_acc, val_loss = self.validate_epoch(self.val_loader)

                if self.args.debugging:
                    return None, None, None
                
                self.epoch_end_routine(train_acc, train_loss, val_acc, val_loss)

        self.train_end_routine(val_acc)

        return (self.best_acc, self.best_epoch, self.class_deviation)

    def prepare_batch(self, batch):
        images, targets = batch
        images = images.to(self.args.device, non_blocking=True)
        targets = targets.to(self.args.device, non_blocking=True)

        return images, targets

    def predict(self, images, targets, train=False):
        with self.amp_autocast():
            output = self.model(images)

            self.saved = save_samples(images, train, self.curr_iter, self.saved, self.args)

            output, loss = self.criterion(output, targets)

        return output, loss

    def train_epoch(self):
        '''vanilla training'''
        self.model.train()
        self.criterion.train()

        losses = AverageMeter()

        top1_meter = AverageMeter()
        topk_meter = AverageMeter()

        for idx, batch in enumerate(self.train_loader):
            images, targets = self.prepare_batch(batch)
            output, loss = self.predict(images, targets, train=True)

            # accuracies
            compute_accuracy(top1_meter, topk_meter, output, targets, top_k=2)

            # ===================backward=====================
            if self.args.gradient_accumulation_steps > 1:
                with self.amp_autocast():
                    loss = loss / self.args.gradient_accumulation_steps
            if self.loss_scaler is not None:
                self.loss_scaler.scale_loss(loss)
            else:
                loss.backward()

            if (idx + 1) % self.args.gradient_accumulation_steps == 0:
                if self.loss_scaler is not None:
                    self.loss_scaler(self.optimizer, clip_grad=self.args.clip_grad,
                                     parameters=model_parameters(self.model))
                else:
                    if self.args.clip_grad is not None:
                        dispatch_clip_grad(model_parameters(self.model), self.args.clip_grad)
                    self.optimizer.step()

                self.optimizer.zero_grad()
                self.lr_scheduler.step_update(num_updates=self.curr_iter)

            # ===================meters=====================
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            losses.update(loss.data.item(), images.size(0))

            self.curr_iter += 1

            if idx % self.args.log_freq == 0:
                lr_curr = self.optimizer.param_groups[0]['lr']
                print_eval_log(self.args, top1_meter, topk_meter, losses,
                               self.train_loader, lr_curr, self.epoch, idx, self.curr_iter,
                               train=True, epoch_metric=False)

            if self.args.debugging:
                return None, None

        print_eval_log(self.args, top1_meter, topk_meter, losses,
                       epoch=self.epoch, train=True, epoch_metric=True)

        self.lr_scheduler.step(self.epoch)

        return round(top1_meter.avg, 4), round(losses.avg, 4)

    def validate_epoch(self, val_loader):
        '''validation'''
        # switch to evaluate mode
        self.model.eval()
        self.criterion.eval()

        losses = AverageMeter()

        top1_meter = AverageMeter()
        topk_meter = AverageMeter()

        if self.epoch == self.args.epochs:
            self.curr_img = 0
            class_correct = [0 for _ in range(self.args.num_classes)]
            class_total = [0 for _ in range(self.args.num_classes)]
            dic_preds = {}

        with torch.no_grad():
            for idx, batch in enumerate(val_loader):
                images, targets = self.prepare_batch(batch)
                output, loss = self.predict(images, targets)

                # accuracies
                compute_accuracy(top1_meter, topk_meter, output, targets, top_k=2)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                if self.epoch == self.args.epochs and self.args.compute_per_class_stats:
                    self.curr_img = calc_per_class_acc(
                        self.args, self.curr_img, output, targets, class_correct,
                        class_total, images, dic_preds)

                reduced_loss = loss.data

                losses.update(reduced_loss.item(), images.size(0))

                if idx % self.args.log_freq == 0:
                    print_eval_log(self.args, top1_meter, topk_meter, losses,
                                   self.val_loader, idx=idx,
                                   train=False, epoch_metric=False)
                        
                if self.args.debugging:
                    return None, None

        # with a single level the weighted average precision is the top-1 accuracy
        self.ap_w = top1_meter.avg

        if self.epoch == self.args.epochs and self.args.compute_per_class_stats:
            try:
                self.class_deviation = calc_class_deviation(self.args, class_correct, class_total, dic_preds)
            except:
                self.class_deviation = 0

        print_eval_log(self.args, top1_meter, topk_meter, losses,
                       epoch=self.epoch, train=False, epoch_metric=True)

        return round(top1_meter.avg, 4), round(losses.avg, 4)

    def epoch_end_routine(self, train_acc, train_loss, val_acc, val_loss):
        lr_curr = self.optimizer.param_groups[0]['lr']
        print('Training...Epoch: {} | LR: {}'.format(self.epoch, lr_curr))

        log_dic = {
            'epoch': self.epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'ap_w': self.ap_w,
            'train_acc_level1': train_acc,
            'val_acc_level1': val_acc,
        }

        if self.args.wandb_log:
            wandb.log(log_dic, step=self.curr_iter)
        
        # save the best model
        if val_acc > self.best_acc:
            self.best_acc = val_acc
            self.best_epoch = self.epoch
            self.save_model(self.best_epoch, val_acc, mode='best')

        # regular saving
        if self.epoch % self.args.save_freq == 0:
            self.save_model(self.epoch, val_acc, mode='epoch')

    def train_end_routine(self, val_acc):
        # save last
        self.save_model(self.epoch, val_acc, mode='last')

    def save_model(self, epoch, acc, mode):
        # Changed here
        state = {
            'config': self.args,
            'epoch': epoch,
            'model': self.model.state_dict(),
            'accuracy': acc,
        }

        if self.args.save_optimizer:
            state['optimizer'] = self.optimizer.state_dict()

        if mode == 'best':
            save_file = osp.join(self.args.results_dir, f'{self.args.model_name}_best.pth')
            print('Saving the best model!')
            torch.save(state, save_file)
        elif mode == 'epoch':
            save_file = osp.join(self.args.results_dir, f'ckpt_epoch_{epoch}.pth')
            print('==> Saving each {} epochs...'.format(self.args.save_freq))
            torch.save(state, save_file)
        elif mode == 'last':
            save_file = osp.join(self.args.results_dir, f'{self.args.model_name}_last.pth')
            print('Saving last epoch')
            torch.save(state, save_file)

    def test(self):
        print(f'Evaluation on test dataloader: ')
        self.epoch = self.args.epochs
        test_acc, _ = self.validate_epoch(self.test_loader)

        if self.args.test_multiple:
            self.epoch = 0
            for i in range(self.args.test_multiple):
                print(f'Testing multiple times: {i}/{self.args.test_multiple}')
                test_acc, _ = self.validate_epoch(self.test_loader)

        if self.args.debugging:
            return None, None
        return (test_acc, self.class_deviation)

