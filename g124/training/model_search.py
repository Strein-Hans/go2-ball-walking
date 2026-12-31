from pathlib import Path
import torch,onnx,numpy as np,sys,os
from phase10_net import core
from actor20 import Gait,data
torch.set_num_threads(1)
class Search(Gait):
    def __init__(self):
        super().__init__(core(Path('../base')),torch.zeros((1,16)),data('cpu'))
        del self.params
    def forward(self,o,h,params):
        self.params=params
        return super().forward(o,h)
net=Search().eval()
torch.onnx.export(net,(torch.zeros(1,57),torch.zeros(1,7),torch.zeros(1,16)),'search20.onnx',input_names=['obs','memory','params'],output_names=['actions','next_memory'],opset_version=17)
onnx.checker.check_model('search20.onnx')
print('SEARCH_READY')
