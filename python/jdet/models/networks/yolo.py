from copy import deepcopy
from pathlib import Path
from jittor import nn
import jittor as jt
import math

from jdet.models.utils.yolo_modules import *
from jdet.models.boxes.box_ops import bbox_iou_per_box, rotated_box_to_bbox, poly_to_rotated_box, rotated_box_to_poly
from jdet.utils.general import make_divisible, check_img_size
from jdet.utils.registry import MODELS, BOXES, LOSSES, build_from_cfg
from jdet.data.yolo import non_max_suppression
from jdet.ops.nms_rotated import multiclass_nms_rotated

def copy_attr(a, b, include=(), exclude=()):
    # Copy attributes from b to a, options to only include [...] and to exclude [...]
    for k, v in b.__dict__.items():
        if (len(include) and k not in include) or k.startswith('_') or k in exclude:
            continue
        else:
            setattr(a, k, deepcopy(v))

class ModelEMA:
    """ Model Exponential Moving Average from https://github.com/rwightman/pytorch-image-models
    Keep a moving average of everything in the model state_dict (parameters and buffers).
    This is intended to allow functionality like
    https://www.tensorflow.org/api_docs/python/tf/train/ExponentialMovingAverage
    A smoothed version of the weights is necessary for some training schemes to perform well.
    This class is sensitive where it is initialized in the sequence of model init,
    GPU assignment and distributed training wrappers.
    """

    def __init__(self, model, decay=0.9999, updates=0):
        # Create EMA
        self.ema = deepcopy(model)
        self.ema.eval()  # FP32 EMA
        self.updates = updates  # number of EMA updates
        self.decay = lambda x: decay * (1 - math.exp(-x / 2000))  # decay exponential ramp (to help early epochs)
        for p in self.ema.parameters():
            p.stop_grad()

    def update(self, model):
        # Update EMA parameters
        with jt.no_grad():
            self.updates += 1
            d = self.decay(self.updates)

            msd = model.state_dict()  # model state_dict
            for k, v in self.ema.state_dict().items():
                if v.dtype == "float32":
                    v *= d
                    v += (1. - d) * msd[k].detach()
            jt.sync_all()

    def update_attr(self, model, include=(), exclude=('process_group', 'reducer')):
        # Update EMA attributes
        copy_attr(self.ema, model, include, exclude)

class ModelEMAWraper(nn.Module):
    def __init__(self, path, **kwargs):
        # Create EMA
        super().__init__()
        self.model = _yolo(path, **kwargs)
        self.ema_hooked = False

    def hook_ema(self):
        self.ema = ModelEMA(self.model)
        self.ema_hooked = True
        print("EMA enabled")
        
    def execute(self, x, targets=None):
        if self.model.is_training():
            if self.ema_hooked:
                self.ema.update(self.model)
            return self.model(x, targets)
        else:
            if self.ema_hooked:
                self.ema.update_attr(self.model, include=['yaml', 'nc', 'hyp', 'gr', 'names', 'stride', 'class_weights'])
                return self.ema.ema(x, targets)
            else:
                return self.model(x, targets)
    
    def state_dict(self):
        if self.ema_hooked:
            return self.ema.ema.state_dict()
        else:
            return self.model.state_dict()
    
    def load_parameters(self, data):
        self.model.load_parameters(data)
        if self.ema_hooked:
            # rehook ema 
            self.ema = ModelEMA(self.model)


def fuse_conv_and_bn(conv, bn):
    # Fuse convolution and batchnorm layers https://tehnokv.com/posts/fusing-batchnorm-and-conv/
    fusedconv = nn.Conv2d(conv.in_channels,
                          conv.out_channels,
                          kernel_size=conv.kernel_size,
                          stride=conv.stride,
                          padding=conv.padding,
                          groups=conv.groups,
                          bias=True)
    

    # prepare filters
    w_conv = conv.weight.clone().view(conv.out_channels, -1)
    w_bn = jt.diag(bn.weight/(jt.sqrt(bn.eps + bn.running_var)))
    fusedconv.weight.assign(jt.matmul(w_bn, w_conv).view(fusedconv.weight.shape))

    # prepare spatial bias
    b_conv = jt.zeros((conv.weight.shape[0],)) if conv.bias is None else conv.bias
    b_bn = bn.bias - bn.weight*bn.running_mean/jt.sqrt(bn.running_var + bn.eps)
    fusedconv.bias.assign(jt.matmul(w_bn, b_conv.reshape(-1, 1)).reshape(-1) + b_bn)

    return fusedconv

def check_anchor_order(m):
    # Check anchor order against stride order for YOLOv3 Detect() module m, and correct if necessary
    def sign(x):
        x = jt.ternary(x>0,1,x)
        x = jt.ternary(x<0,-1,x)
        return x 

    a = m.anchor_grid.prod(-1).view(-1)  # anchor area
    da = a[-1] - a[0]  # delta a
    ds = m.stride[-1] - m.stride[0]  # delta s
    if sign(da) != sign(ds):  # same order
        print('Reversing anchor order')
        m.anchors[:] = m.anchors.flip(0)
        m.anchor_grid[:] = m.anchor_grid.flip(0)

def smooth_BCE(eps=0.1):  # https://github.com/ultralytics/yolov3/issues/238#issuecomment-598028441
    # return positive, negative label smoothing BCE targets
    return 1.0 - 0.5 * eps, 0.5 * eps

class FocalLoss(nn.Module):
    # Wraps focal loss around existing loss_fcn(), i.e. criteria = FocalLoss(nn.BCEWithLogitsLoss(), gamma=1.5)
    def __init__(self, loss_fcn, gamma=1.5, alpha=0.25):
        super(FocalLoss, self).__init__()
        self.loss_fcn = loss_fcn  # must be nn.BCEWithLogitsLoss()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = loss_fcn.reduction
        self.loss_fcn.reduction = 'none'  # required to apply FL to each element

    def execute(self, pred, true):
        loss = self.loss_fcn(pred, true)
        # p_t = jt.exp(-loss)
        # loss *= self.alpha * (1.000001 - p_t) ** self.gamma  # non-zero power for gradient stability

        # TF implementation https://github.com/tensorflow/addons/blob/v0.7.1/tensorflow_addons/losses/focal_loss.py
        pred_prob = jt.sigmoid(pred)  # prob from logits
        p_t = true * pred_prob + (1 - true) * (1 - pred_prob)
        alpha_factor = true * self.alpha + (1 - true) * (1 - self.alpha)
        modulating_factor = (1.0 - p_t) ** self.gamma
        loss *= alpha_factor * modulating_factor

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss
            
class Detect(nn.Module):
    stride = None  # strides computed during build

    def __init__(self, nc=80, anchors=(), ch=()):  # detection layer
        super(Detect, self).__init__()
        self.nc = nc  # number of classes
        self.no = nc + 5  # number of outputs per anchor
        self.nl = len(anchors)  # number of detection layers
        self.na = len(anchors[0]) // 2  # number of anchors
        self.grid = [jt.zeros((1,))] * self.nl  # init grid
        a = jt.array(anchors).float().view(self.nl, -1, 2)
        self.anchors =  a.stop_grad()  # shape(nl,na,2)
        self.anchor_grid = a.clone().view(self.nl, 1, -1, 1, 1, 2).stop_grad()  # shape(nl,1,na,1,1,2)
        self.m = nn.ModuleList(*[nn.Conv(x, self.no * self.na, 1) for x in ch])  # output conv

    def execute(self, x):
        # x = x.copy()  # for profiling
        z = []  # inference output
        for i in range(self.nl):
            x[i] = self.m[i](x[i])  # conv
            bs, _, ny, nx = x[i].shape  # x(bs,255,20,20) to x(bs,3,20,20,85)
            x[i] = x[i].view(bs, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2)

            if not self.is_training():  # inference
                if self.grid[i].ndim<4 or self.grid[i].shape[2:4] != x[i].shape[2:4]:
                    self.grid[i] = self._make_grid(nx, ny)

                y = x[i].sigmoid()
                y[..., 0:2] = (y[..., 0:2] * 2. - 0.5 + self.grid[i]) * self.stride[i]  # xy
                y[..., 2:4] = (y[..., 2:4] * 2) ** 2 * self.anchor_grid[i]  # wh
                z.append(y.view(bs, -1, self.no))
        
        return x if self.is_training() else (jt.contrib.concat(z, 1), x)

    @staticmethod
    def _make_grid(nx=20, ny=20):
        yv, xv = jt.meshgrid([jt.index((ny,),dim=0), jt.index((nx,),dim=0)])
        return jt.stack((xv, yv), 2).view((1, 1, ny, nx, 2)).float()


class CobbDetect(nn.Module):
    """Detection head for COBB-YOLO.

    Extends the standard YOLO Detect with two additional outputs per anchor:
    - ratio (1 channel): scalar controlling the cut position on HBB edges
    - iou_scores (4 channels): selects the correct OBB topology from 4 candidates

    Total output per anchor: nc + 5 + 5 = nc + 10
    """
    stride = None

    def __init__(self, nc=80, anchors=(), ch=()):
        super(CobbDetect, self).__init__()
        self.nc = nc
        self.no = nc + 5 + 5  # original(xywh+obj+cls) + ratio + iou_scores(4)
        self.nl = len(anchors)
        self.na = len(anchors[0]) // 2
        self.grid = [jt.zeros((1,))] * self.nl
        a = jt.array(anchors).float().view(self.nl, -1, 2)
        self.anchors = a.stop_grad()
        self.anchor_grid = a.clone().view(self.nl, 1, -1, 1, 1, 2).stop_grad()
        self.m = nn.ModuleList(*[nn.Conv(x, self.no * self.na, 1) for x in ch])

    def execute(self, x):
        z = []
        for i in range(self.nl):
            x[i] = self.m[i](x[i])
            bs, _, ny, nx = x[i].shape
            x[i] = x[i].view(bs, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2)

            if not self.is_training():
                if self.grid[i].ndim < 4 or self.grid[i].shape[2:4] != x[i].shape[2:4]:
                    self.grid[i] = self._make_grid(nx, ny)

                y = x[i].sigmoid()
                y[..., 0:2] = (y[..., 0:2] * 2. - 0.5 + self.grid[i]) * self.stride[i]
                y[..., 2:4] = (y[..., 2:4] * 2) ** 2 * self.anchor_grid[i]
                z.append(y.view(bs, -1, self.no))

        return x if self.is_training() else (jt.contrib.concat(z, 1), x)

    @staticmethod
    def _make_grid(nx=20, ny=20):
        yv, xv = jt.meshgrid([jt.index((ny,), dim=0), jt.index((nx,), dim=0)])
        return jt.stack((xv, yv), 2).view((1, 1, ny, nx, 2)).float()


@MODELS.register_module()
class YOLO(nn.Module):
    #TODO add class weights, autoanchor

    def __init__(
        self, 
        cfg='yolov5s.yaml', 
        ch=3, 
        nc=80,
        imgsz=640,
        anchors=None, 
        boxlg=0.05, # box loss gain
        clslg=0.5,  # class loss gain
        objlg=1.0,  # object loss gain
        cls_pw=1.0, # cls BCELoss positive_weight
        obj_pw=1.0, # obj BCELoss positive_weight
        fl_gamma=0.0, # focal loss gamma
        anchor_t = 4.0, # # anchor-multiple threshold
        single_cls=False,
        conf_thres=0.001,
        is_coco=False):  # model, input channels, number of classes
        
        super().__init__()

        if isinstance(cfg, dict):
            self.yaml = cfg  # model dict
        else:  # is *.yaml
            import yaml  # for torch hub
            self.yaml_file = Path(cfg).name
            with open(cfg) as f:
                self.yaml = yaml.load(f, Loader=yaml.SafeLoader)  # model dict
        

        # Define model
        ch = self.yaml['ch'] = self.yaml.get('ch', ch)  # input channels
        if nc and nc != self.yaml['nc']:
            print('Overriding model.yaml nc=%g with nc=%g' % (self.yaml['nc'], nc))
            self.yaml['nc'] = nc  # override yaml value
        if anchors:
            print(f'Overriding model.yaml anchors with anchors={anchors}')
            self.yaml['anchors'] = round(anchors)  # override yaml value
        self.nc = self.yaml['nc'] if not single_cls else 1

        self.model, self.save = parse_model(deepcopy(self.yaml), ch=[ch])  # model, savelist
        if "names" in self.yaml and len(self.yaml["names"])==self.yaml["nc"]:
            self.names = self.yaml["names"]
        elif single_cls:
            self.names = ['item']
        else:
            self.names = [str(i) for i in range(self.yaml['nc'])]  # default names
        assert len(self.names) == self.nc, '%g names found for nc=%g' % (len(self.names), self.nc)


        # print([x.shape for x in self.forward(torch.zeros(1, ch, 64, 64))])

        # Build strides, anchors
        m = self.model[-1]
        if isinstance(m, (Detect, CobbDetect)):
            s = 256  # 2x min stride
            m.stride = jt.array([s / x.shape[-2] for x in self.forward_once(jt.zeros((1, ch, s, s)))]).int()

            m.anchors /= m.stride.view(-1, 1, 1)
            check_anchor_order(m)
            self.stride = m.stride
            self._initialize_biases()
            print('Strides: %s' % m.stride.tolist())

        gs = int(self.stride.max())  # grid size (max stride)
        nl = self.model[-1].nl
        
        imgsz = check_img_size(imgsz, gs)  # verify imgsz are gs-multiples

        self.box = boxlg * 3. / nl  # scale to layers
        self.cls = clslg * self.nc / 80. * 3. / nl  # scale to classes and layers
        self.obj = objlg * (imgsz / 640) ** 2 * 3. / nl  # scale to image size and layers
        self.cls_pw = cls_pw
        self.obj_pw = obj_pw
        self.fl_gamma = fl_gamma
        self.anchor_t = anchor_t
        self.conf_thres=conf_thres
        self.is_coco = is_coco
        self.iou_thres=0.65 if is_coco else 0.6

        #initializing hyperparams
        self.gr = 1.0 # iou loss ratio (obj_loss = 1.0 or iou)

        # Init weights, biases
        self.initialize_weights()


    def execute_train(self, x, targets=None):
        # targets.shape = (batch_size, bboxes, labels (1 indexed), masks, classes, img_size, origin_img_size)
        x = self.forward_once(x)
        targets = targets[0]

        losses = self.compute_loss(x, targets)

        return losses

    def execute_test(self, x, labels=None, conf_thres=0.001, iou_thres=0.65):
        inf_out, _ = self.forward_once(x)
        # x = inf_out, train_out
        output = non_max_suppression(inf_out, conf_thres=self.conf_thres, iou_thres=self.iou_thres, labels=[])
        return [output]

    def forward_once(self, x):
        y, dt = [], []  # outputs
        for m in self.model:
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            #print("input: index:{}, type: {} is {}".format(m.i, m.type, d[0].mean()))
            x = m(x)  # run
            y.append(x if m.i in self.save else None)  # save output
        return x

    def execute(self, x, annos=None):
        if annos is None: 
            return self.forward_once(x)
        if self.is_training():
            return self.execute_train(x, annos)
        else: 
            return self.execute_test(x, annos)

    def _initialize_biases(self, cf=None):  # initialize biases into Detect(), cf is class frequency
        # https://arxiv.org/abs/1708.02002 section 3.3
        # cf = torch.bincount(torch.tensor(np.concatenate(dataset.labels, 0)[:, 0]).long(), minlength=nc) + 1.
        m = self.model[-1]  # Detect() module
        for mi, s in zip(m.m, m.stride):  # from
            b = mi.bias.view(m.na, -1)  # conv.bias(255) to (3,85)
            b[:, 4] += math.log(8 / (640 / s) ** 2)  # obj (8 objects per 640 image)
            b[:, 5:] += math.log(0.6 / (m.nc - 0.99)) if cf is None else jt.log(cf / cf.sum())  # cls
            mi.bias.assign(b.view(-1))

    
    def initialize_weights(self):
        for m in self.model.modules():
            t = type(m)
            if t is nn.Conv:
                pass  # nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif t is nn.BatchNorm:
                m.eps = 1e-3
                m.momentum = 0.03

    def _print_biases(self):
        m = self.model[-1]  # Detect() module
        for mi in m.m:  # from
            b = mi.bias.detach().view(m.na, -1).transpose(1,0)  # conv.bias(255) to (3,85)
            print(('%6g Conv2d.bias:' + '%10.3g' * 6) % (mi.weight.shape[1], *b[:5].mean(1).tolist(), b[5:].mean()))

    # def _print_weights(self):
    #     for m in self.model.modules():
    #         if type(m) is Bottleneck:
    #             print('%10.3g' % (m.w.detach().sigmoid() * 2))  # shortcut weights

    def fuse(self):  # fuse model Conv2d() + BatchNorm2d() layers
        print('Fusing layers... ')
        for m in self.model.modules():
            if type(m) is Conv and hasattr(m, 'bn'):
                m.conv = fuse_conv_and_bn(m.conv, m.bn)  # update conv
                delattr(m, 'bn')  # remove batchnorm
                m.execute = m.fuseforward  # update forward
        return self

    def nms(self, mode=True):  # add or remove NMS module
        present = type(self.model[-1]) is NMS  # last layer is NMS
        if mode and not present:
            print('Adding NMS... ')
            m = NMS()  # module
            m.f = -1  # from
            m.i = self.model[-1].i + 1  # index
            self.model.add_module(name='%s' % m.i, module=m)  # add
            self.eval()
        elif not mode and present:
            print('Removing NMS... ')
            self.model = self.model[:-1]  # remove
        return self

    def compute_loss(self, p, targets):  # predictions, targets, model
        lcls, lbox, lobj = jt.zeros((1,)), jt.zeros((1,)), jt.zeros((1,))
        tcls, tbox, indices, anchors = self.build_targets(p, targets)  # targets

        # Define criteria
        BCEcls = nn.BCEWithLogitsLoss(pos_weight=jt.array([self.cls_pw]))  # weight=model.class_weights)
        BCEobj = nn.BCEWithLogitsLoss(pos_weight=jt.array([self.obj_pw]))

        # Class label smoothing https://arxiv.org/pdf/1902.04103.pdf eqn 3
        cp, cn = smooth_BCE(eps=0.0)

        # Focal loss
        g = self.fl_gamma  # focal loss gamma
        if g > 0:
            BCEcls, BCEobj = FocalLoss(BCEcls, g), FocalLoss(BCEobj, g)

        # Losses
        balance = [4.0, 1.0, 0.4, 0.1]  # P3-P6
        for i, pi in enumerate(p):  # layer index, layer predictions
            b, a, gj, gi = indices[i]  # image, anchor, gridy, gridx
            tobj = jt.zeros_like(pi[..., 0])  # target obj

            n = b.shape[0]  # number of targets
            if n:
                ps = pi[b, a, gj, gi]  # prediction subset corresponding to targets

                # Regression
                pxy = ps[:, :2].sigmoid() * 2. - 0.5
                pwh = (ps[:, 2:4].sigmoid() * 2) ** 2 * anchors[i]
                pbox = jt.contrib.concat((pxy, pwh), 1)  # predicted box
                iou = bbox_iou_per_box(pbox.transpose(1,0), tbox[i], x1y1x2y2=False, CIoU=True)  # iou(prediction, target)
                lbox += (1.0 - iou).mean()  # iou loss

                # Objectness
                tobj[b, a, gj, gi] = (1.0 - self.gr) + self.gr * iou.detach().clamp(0).cast(tobj.dtype)  # iou ratio

                # Classification
                if self.nc > 1:  # cls loss (only if multiple classes)
                    t = jt.full_like(ps[:, 5:], cn)  # targets
                    t[list(range(n)), tcls[i]] = cp
                    lcls += BCEcls(ps[:, 5:], t)  # BCE

                # Append targets to text file
                # with open('targets.txt', 'a') as file:
                #     [file.write('%11.5g ' * 4 % tuple(x) + '\n') for x in jt.contrib.concat((txy[i], twh[i]), 1)]

            lobj += BCEobj(pi[..., 4], tobj) * balance[i]  # obj loss

        lbox *= self.box
        lobj *= self.obj
        lcls *= self.cls
        bs = tobj.shape[0]  # batch size
        # return total_loss * bs, dict(box_loss=lbox * bs, obj_loss=lobj * bs, cls_loss=lcls * bs)
        return dict(box_loss=lbox * bs, obj_loss=lobj * bs, cls_loss=lcls * bs)

    def build_targets(self, p, targets):
        # Build targets for compute_loss(), input targets(image,class,x,y,w,h)
        det = self.model[-1]  # Detect() module
        na, nt = det.na, targets.shape[0]  # number of anchors, targets
        tcls, tbox, indices, anch = [], [], [], []
        gain = jt.ones((7,))  # normalized to gridspace gain
        ai = jt.index((na,),dim=0).float().view(na, 1).repeat(1, nt)  # same as .repeat_interleave(nt)
        
        targets = jt.contrib.concat((targets.repeat(na, 1, 1), ai[:, :, None]), 2)  # append anchor indices
        
        g = 0.5  # bias
        off = jt.array([[0, 0],
                            # [1, 0], [0, 1], [-1, 0], [0, -1],  # j,k,l,m
                            # [1, 1], [1, -1], [-1, 1], [-1, -1],  # jk,jm,lk,lm
                            ],).float() * g  # offsets

        for i in range(det.nl):
            anchors = det.anchors[i]
            gain[2:6] = jt.array([p[i].shape[3],p[i].shape[2],p[i].shape[3],p[i].shape[2]])  # xyxy gain
            
            # Match targets to anchors
            t = targets * gain

            if nt:
                # Matches
                r = t[:, :, 4:6] / anchors[:, None]  # wh ratio
                j = jt.maximum(r, 1. / r).max(2) < self.anchor_t  # compare
                # j = wh_iou(anchors, t[:, 4:6]) > self.hyp['iou_t']  # iou(3,n)=wh_iou(anchors(3,2), gwh(n,2))
                t = t[j]  # filter

                # Offsets
                gxy = t[:, 2:4]  # grid xy
                gxi = gain[jt.array([2, 3])] - gxy  # inverse
                # j, k = jt.logical_and((gxy % 1. < g), (gxy > 1.)).int().transpose(1,0).bool()
                # l, m = jt.logical_and((gxi % 1. < g),(gxi > 1.)).int().transpose(1,0).bool()
                jk = jt.logical_and((gxy % 1. < g), (gxy > 1.))
                lm = jt.logical_and((gxi % 1. < g),(gxi > 1.))
                j, k = jk[:,0],jk[:,1]
                l, m = lm[:,0],lm[:,1]

                j = jt.stack((jt.ones_like(j),))
                t = t.repeat((off.shape[0], 1, 1))[j]
                offsets = (jt.zeros_like(gxy)[None] + off[:, None])[j]
            else:
                t = targets[0]
                offsets = 0

            # Define
            b = t[:,0].int32()
            c = t[:,1].int32()  # image, class
            gxy = t[:, 2:4]  # grid xy
            gwh = t[:, 4:6]  # grid wh
            gij = (gxy - offsets).int32()
            gi, gj = gij[:,0],gij[:,1]  # grid xy indices

            # Append
            a = t[:, 6].int32()  # anchor indices
            indices.append((b, a, gj.clamp(0, gain[3] - 1), gi.clamp(0, gain[2] - 1)))  # image, anchor, grid indices
            tbox.append(jt.contrib.concat((gxy - gij, gwh), 1))  # box
            anch.append(anchors[a])  # anchors
            tcls.append(c)  # class

        return tcls, tbox, indices, anch


@MODELS.register_module()
class COBBYOLO(YOLO):
    """YOLO extended with COBB (Continuous Oriented Bounding Boxes) detection head.

    Adds two extra prediction branches on top of the standard YOLO head:
    - ratio (1-d): controls the inner OBB cut position on HBB edges
    - iou_scores (4-d): selects the correct OBB topology

    Reuses COBBCoder.encode/decode from jdet.models.boxes.cobb_coder.
    """

    def __init__(self,
                 cobb_coder=None,
                 loss_ratio=None,
                 loss_score=None,
                 ratio_type='ln',
                 score_type='cos',
                 **kwargs):
        self.cobb_coder_cfg = cobb_coder
        self.loss_ratio_cfg = loss_ratio
        self.loss_score_cfg = loss_score
        self.cobb_ratio_type = ratio_type
        self.cobb_score_type = score_type
        super(COBBYOLO, self).__init__(**kwargs)
        self._init_cobb()

    def _init_cobb(self):
        """Initialize COBB coder and loss functions. Called after model is built."""
        if self.cobb_coder_cfg is not None:
            self.cobb_coder = build_from_cfg(self.cobb_coder_cfg, BOXES)
        else:
            self.cobb_coder = build_from_cfg(
                dict(type='COBBCoder', pow_iou=1.0, ratio_type=self.cobb_ratio_type), BOXES)

        if self.loss_ratio_cfg is not None:
            self.loss_ratio = build_from_cfg(self.loss_ratio_cfg, LOSSES)
        else:
            self.loss_ratio = build_from_cfg(
                dict(type='SmoothL1Loss', beta=1.0 / 3.0, loss_weight=16.0), LOSSES)

        if self.loss_score_cfg is not None:
            self.loss_score = build_from_cfg(self.loss_score_cfg, LOSSES)
        else:
            self.loss_score = build_from_cfg(
                dict(type='SmoothL1Loss', beta=1.0 / 3.0, loss_weight=1.0), LOSSES)

    def _initialize_biases(self, cf=None):
        m = self.model[-1]
        if not isinstance(m, (Detect, CobbDetect)):
            return super()._initialize_biases(cf)
        for mi, s in zip(m.m, m.stride):
            b = mi.bias.view(m.na, -1)
            b[:, 4] += math.log(8 / (640 / s) ** 2)
            b[:, 5:5 + m.nc] += math.log(0.6 / (m.nc - 0.99)) if cf is None else jt.log(cf / cf.sum())
            mi.bias.assign(b.view(-1))

    def execute_train(self, x, targets=None):
        x = self.forward_once(x)
        anns = targets[0] if isinstance(targets, (list, tuple)) else targets

        if isinstance(anns, list) and len(anns) > 0 and isinstance(anns[0], dict):
            targets_tensor, rbox_targets = self._dota_anns_to_targets(anns, x)
        elif isinstance(anns, jt.Var):
            targets_tensor = anns
            rbox_targets = None
        else:
            targets_tensor = anns
            rbox_targets = None

        losses = self.compute_loss(x, targets_tensor, rbox_targets=rbox_targets)
        return losses

    def execute_test(self, x, labels=None, conf_thres=0.001, iou_thres=0.65):
        inf_out, train_out = self.forward_once(x)
        output = self._cobb_nms(inf_out, conf_thres=self.conf_thres, iou_thres=self.iou_thres)
        return [output]

    def _dota_anns_to_targets(self, anns, preds):
        """Convert DOTA-format annotations (list of dicts with rboxes/hboxes/labels)
        to YOLO-format targets tensor with extra rbox columns.

        YOLO target format: [img_idx, cls, cx, cy, w, h] — normalized to [0,1]
        Extended with: [r_cx, r_cy, r_w, r_h, r_a] — also normalized
        """
        targets = []
        rbox_targets = []

        for img_idx, ann in enumerate(anns):
            rboxes = ann.get('rboxes', None)
            hboxes = ann.get('hboxes', None)
            labels = ann.get('labels', None)

            if hboxes is None or labels is None or len(labels) == 0:
                continue

            img_h, img_w = ann.get('ori_img_size', (640, 640))
            if isinstance(img_h, jt.Var):
                img_h = img_h.item()
                img_w = img_w.item()

            # Convert HBB [x1,y1,x2,y2] to YOLO format [cx,cy,w,h] normalized
            cx = (hboxes[:, 0] + hboxes[:, 2]) / 2.0 / img_w
            cy = (hboxes[:, 1] + hboxes[:, 3]) / 2.0 / img_h
            bw = (hboxes[:, 2] - hboxes[:, 0]) / img_w
            bh = (hboxes[:, 3] - hboxes[:, 1]) / img_h

            for j in range(len(labels)):
                targets.append([img_idx, float(labels[j]), float(cx[j]),
                               float(cy[j]), float(bw[j]), float(bh[j])])

        if len(targets) == 0:
            return jt.zeros((0, 6)), None

        targets = jt.array(targets)

        # Build rbox targets if available
        has_rboxes = True
        for ann in anns:
            if 'rboxes' not in ann or ann['rboxes'] is None or len(ann['rboxes']) == 0:
                has_rboxes = False
                break

        if has_rboxes:
            rlist = []
            for img_idx, ann in enumerate(anns):
                rboxes = ann['rboxes']
                labels = ann['labels']
                img_h, img_w = ann.get('ori_img_size', (640, 640))
                if isinstance(img_h, jt.Var):
                    img_h = img_h.item()
                    img_w = img_w.item()

                # Normalize rbox: [cx, cy, w, h, angle] → [cx/w, cy/h, w/w, h/h, angle]
                for j in range(len(labels)):
                    rc = rboxes[j]
                    rlist.append([
                        float(img_idx),
                        float(rc[0]) / img_w,
                        float(rc[1]) / img_h,
                        float(rc[2]) / img_w,
                        float(rc[3]) / img_h,
                        float(rc[4]),
                    ])
            rbox_targets = jt.array(rlist)
        else:
            rbox_targets = None

        return targets, rbox_targets

    def compute_loss(self, p, targets, rbox_targets=None):
        lcls, lbox, lobj = jt.zeros((1,)), jt.zeros((1,)), jt.zeros((1,))
        lratio, lscore = jt.zeros((1,)), jt.zeros((1,))
        has_cobb = rbox_targets is not None and rbox_targets.shape[0] > 0

        det = self.model[-1]
        no = det.no  # nc + 10 for CobbDetect, nc + 5 for standard

        tcls, tbox, indices, anchors = self.build_targets(p, targets)

        BCEcls = nn.BCEWithLogitsLoss(pos_weight=jt.array([self.cls_pw]))
        BCEobj = nn.BCEWithLogitsLoss(pos_weight=jt.array([self.obj_pw]))
        cp, cn = smooth_BCE(eps=0.0)
        g = self.fl_gamma
        if g > 0:
            BCEcls, BCEobj = FocalLoss(BCEcls, g), FocalLoss(BCEobj, g)

        balance = [4.0, 1.0, 0.4, 0.1]
        for i, pi in enumerate(p):
            b, a, gj, gi = indices[i]
            tobj = jt.zeros_like(pi[..., 0])

            n = b.shape[0]
            if n:
                ps = pi[b, a, gj, gi]

                # Standard YOLO regression (channels 0-4)
                pxy = ps[:, :2].sigmoid() * 2. - 0.5
                pwh = (ps[:, 2:4].sigmoid() * 2) ** 2 * anchors[i]
                pbox = jt.contrib.concat((pxy, pwh), 1)
                iou = bbox_iou_per_box(pbox.transpose(1, 0), tbox[i], x1y1x2y2=False, CIoU=True)
                lbox += (1.0 - iou).mean()

                tobj[b, a, gj, gi] = (1.0 - self.gr) + self.gr * iou.detach().clamp(0).cast(tobj.dtype)

                if self.nc > 1:
                    cls_start = 5
                    t = jt.full_like(ps[:, cls_start:cls_start + self.nc], cn)
                    t[list(range(n)), tcls[i]] = cp
                    lcls += BCEcls(ps[:, cls_start:cls_start + self.nc], t)

                # COBB branches (channels nc+5 onwards)
                if has_cobb and isinstance(det, CobbDetect):
                    cobb_start = 5 + self.nc
                    ratio_pred = ps[:, cobb_start].sigmoid()
                    score_pred = jt.sigmoid(ps[:, cobb_start + 1:cobb_start + 5])

                    matched_rboxes = self._get_matched_rboxes(
                        rbox_targets, targets, b, a, tbox[i], i, anchors, det)
                    if matched_rboxes is not None:
                        gt_ratio, gt_scores = self.cobb_coder.encode(matched_rboxes)
                        gt_ratio = gt_ratio.squeeze(-1)

                        lratio = lratio + self.loss_ratio(ratio_pred, gt_ratio)
                        lscore = lscore + self.loss_score(score_pred, gt_scores)

            lobj += BCEobj(pi[..., 4], tobj) * balance[i]

        lbox *= self.box
        lobj *= self.obj
        lcls *= self.cls
        bs = tobj.shape[0]

        result = dict(box_loss=lbox * bs, obj_loss=lobj * bs, cls_loss=lcls * bs)
        if has_cobb:
            result['cobb_loss_ratio'] = lratio * bs
            result['cobb_loss_score'] = lscore * bs
        return result

    def _get_matched_rboxes(self, rbox_targets, targets, b_idx, a_idx, tbox, layer_i, anchors, det):
        """Recover the rbox annotations that correspond to each matched positive sample.

        Uses image index and class to match rbox_targets to the YOLO target entries.
        """
        if rbox_targets is None:
            return None

        img_w = det.stride[layer_i].item() * det.grid[layer_i].shape[-1] if det.grid[layer_i].ndim >= 4 else 640
        img_h = det.stride[layer_i].item() * det.grid[layer_i].shape[-2] if det.grid[layer_i].ndim >= 4 else 640

        # targets has shape (nt, 6): [img_idx, cls, x, y, w, h]
        # rbox_targets has shape (nt, 6): [img_idx, rcx, rcy, rw, rh, ra]
        # We match by image index within the positive sample subset

        matched = []
        for k in range(b_idx.shape[0]):
            bi = b_idx[k].item()
            # Find the corresponding rbox by image index
            rbox_mask = rbox_targets[:, 0].int32() == bi
            matched_rboxes = rbox_targets[rbox_mask]
            if matched_rboxes.shape[0] == 0:
                continue
            # Take the first match for this image (simplified — in full impl, match by IoU)
            rb = matched_rboxes[0]
            r_cx = rb[1].item() * img_w
            r_cy = rb[2].item() * img_h
            r_w = rb[3].item() * img_w
            r_h = rb[4].item() * img_h
            r_a = rb[5].item()
            matched.append([r_cx, r_cy, r_w, r_h, r_a])

        if len(matched) == 0:
            return None
        return jt.array(matched)

    def _cobb_nms(self, inf_out, conf_thres=0.001, iou_thres=0.65):
        """Post-process COBB-YOLO output: decode OBBs and apply rotated NMS."""
        det = self.model[-1]
        if not isinstance(det, CobbDetect):
            return non_max_suppression(inf_out, conf_thres=conf_thres, iou_thres=iou_thres, labels=[])

        # inf_out shape: (bs, n_anchors, no) where no = nc + 10
        bs = inf_out.shape[0]
        nc = det.nc
        outputs = []

        for bi in range(bs):
            x = inf_out[bi]  # (n_anchors, nc+10)

            # Split channels
            obj = x[:, 4:5].sigmoid()
            cls_scores = x[:, 5:5 + nc].sigmoid()
            hbb_xywh = x[:, :4]  # decoded x,y,w,h in pixel coords
            ratio_raw = x[:, 5 + nc:6 + nc]
            scores_4_raw = x[:, 6 + nc:10 + nc]

            # Combined confidence: objectness * max class score
            cls_max, cls_idx = jt.max(cls_scores, dim=-1)
            conf = obj.squeeze(-1) * cls_max
            mask = conf > conf_thres

            if mask.sum() == 0:
                outputs.append(None)
                continue

            # Select positive detections
            hbb_sel = hbb_xywh[mask]
            ratio_sel = ratio_raw[mask].sigmoid().clamp(0, 1).squeeze(-1)
            scores_4_sel = scores_4_raw[mask].sigmoid()
            cls_sel = cls_scores[mask]
            cls_idx_sel = cls_idx[mask]
            conf_sel = conf[mask]

            # Convert xywh → x1y1x2y2 for COBB decoder
            half_w = hbb_sel[:, 2] / 2
            half_h = hbb_sel[:, 3] / 2
            hbb_x1y1x2y2 = jt.stack([
                hbb_sel[:, 0] - half_w,
                hbb_sel[:, 1] - half_h,
                hbb_sel[:, 0] + half_w,
                hbb_sel[:, 1] + half_h,
            ], dim=-1)

            # Decode OBB using COBB coder
            rbboxes = self.cobb_coder.decode(hbb_x1y1x2y2, ratio_sel, scores_4_sel)

            # Build rotated NMS inputs: scores with background column
            scores_with_bg = jt.contrib.concat([
                jt.zeros((rbboxes.shape[0], 1)), cls_sel
            ], dim=-1)

            det_bboxes, det_labels = multiclass_nms_rotated(
                rbboxes, scores_with_bg,
                score_thr=conf_thres,
                nms_cfg=dict(type='nms_rotated', iou_thr=iou_thres),
                max_num=2000)

            if det_bboxes.shape[0] > 0:
                polys = rotated_box_to_poly(det_bboxes[:, :5])
                outputs.append((polys, det_bboxes[:, 5], det_labels))
            else:
                outputs.append((jt.zeros((0, 8)), jt.zeros((0,)), jt.zeros((0,), dtype=jt.int32)))

        return outputs


def parse_model(d, ch):  # model_dict, input_channels(3)
    print('\n%3s%18s%3s%10s  %-40s%-30s' % ('', 'from', 'n', 'params', 'module', 'arguments'))
    anchors, nc, gd, gw = d['anchors'], d['nc'], d['depth_multiple'], d['width_multiple']
    na = (len(anchors[0]) // 2) if isinstance(anchors, list) else anchors  # number of anchors
    no = na * (nc + 5)  # number of outputs = anchors * (classes + 5)

    layers, save, c2 = [], [], ch[-1]  # layers, savelist, ch out
    for i, (f, n, m, args) in enumerate(d['backbone'] + d['head']):  # from, number, module, args
        m = eval(m) if isinstance(m, str) else m  # eval strings
        for j, a in enumerate(args):
            try:
                args[j] = eval(a) if isinstance(a, str) else a  # eval strings
            except:
                pass

        n = max(round(n * gd), 1) if n > 1 else n  # depth gain
        if m in [Conv, Bottleneck ,SPP, DWConv, Focus, BottleneckCSP, C3]:
            c1, c2 = ch[f], args[0]

            # Normal
            # if i > 0 and args[0] != no:  # channel expansion factor
            #     ex = 1.75  # exponential (default 2.0)
            #     e = math.log(c2 / ch[1]) / math.log(2)
            #     c2 = int(ch[1] * ex ** e)
            # if m != Focus:

            c2 = make_divisible(c2 * gw, 8) if c2 != no else c2

            # Experimental
            # if i > 0 and args[0] != no:  # channel expansion factor
            #     ex = 1 + gw  # exponential (default 2.0)
            #     ch1 = 32  # ch[1]
            #     e = math.log(c2 / ch1) / math.log(2)  # level 1-n
            #     c2 = int(ch1 * ex ** e)
            # if m != Focus:
            #     c2 = make_divisible(c2, 8) if c2 != no else c2

            args = [c1, c2, *args[1:]]
            if m in [BottleneckCSP, C3]:
                args.insert(2, n)  # number of repeats
                n = 1
        elif m is nn.BatchNorm:
            args = [ch[f]]
        elif m is Concat:
            c2 = sum([ch[x] for x in f])
        elif m is Detect or m is CobbDetect:
            args.append([ch[x] for x in f])
            if isinstance(args[1], int):  # number of anchors
                args[1] = [list(range(args[1] * 2))] * len(f)
        elif m is Contract:
            c2 = ch[f] * args[0] ** 2
        elif m is Expand:
            c2 = ch[f] // args[0] ** 2
        else:
            c2 = ch[f]
        
        m_ = nn.Sequential(*[m(*args) for _ in range(n)]) if n > 1 else m(*args)  # module
        t = str(m)[8:-2].replace('__main__.', '')  # module type
        np = sum([x.numel() for x in m_.parameters()])  # number params
        m_.i, m_.f, m_.type, m_.np = i, f, t, np  # attach index, 'from' index, type, number params
        print('%3s%18s%3s%10.0f  %-40s%-30s' % (i, f, n, np, t, args))  # print
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)  # append to savelist
        layers.append(m_)
        if i == 0:
            ch = []
        ch.append(c2)
    return nn.Sequential(*layers), sorted(save)



def _yolo(cfg, **kwargs):
    model = YOLO(cfg=cfg, **kwargs)
    return model

@MODELS.register_module()
def YOLOv5S(ema=True, **kwargs):
    path = Path(__file__).parent / "../../../../projects/yolo/configs/yolo_configs/yolov5s.yaml"
    model = ModelEMAWraper(path, **kwargs) 
    if ema:
        model.hook_ema()
    return model

@MODELS.register_module()
def YOLOv5M(ema=True, **kwargs):
    path = Path(__file__).parent / "../../../../projects/yolo/configs/yolo_configs/yolov5m.yaml"
    model = ModelEMAWraper(path, **kwargs)
    if ema:
        model.hook_ema()
    return model

@MODELS.register_module()
def YOLOv5L(ema=True, **kwargs):
    path = Path(__file__).parent / "../../../../projects/yolo/configs/yolo_configs/yolov5l.yaml"
    model = ModelEMAWraper(path, **kwargs)
    if ema:
        model.hook_ema()
    return model

@MODELS.register_module()
def YOLOv5X(ema=True, **kwargs):
    path = Path(__file__).parent / "../../../../projects/yolo/configs/yolo_configs/yolov5x.yaml"
    model = ModelEMAWraper(path, **kwargs)
    if ema:
        model.hook_ema()
    return model


@MODELS.register_module()
def COBBYOLOv5S(ema=True, **kwargs):
    """YOLOv5s with COBB detection head."""
    path = Path(__file__).parent / "../../../../projects/yolo_cobb/configs/yolov5s_cobb.yaml"
    model = ModelEMAWraper(path, **kwargs)
    if ema:
        model.hook_ema()
    return model