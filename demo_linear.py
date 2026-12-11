import torch
from einops import einsum
from torch import nn



class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None,dtype=None):
        super(Linear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        weight=torch.empty(out_features, in_features)
        std=(2/(in_features+out_features))**0.5
        nn.init.trunc_normal_(weight, std=std,a=-3 * std, b=3 * std)
        self.weight = nn.Parameter(weight)
    def forward(self, x):
        return einsum(x,self.weight,"… d_in, d_out d_in -> … d_out")
class Embedding(nn.Module):
    def __init__(self, vocab_size, d_model, device=None,dtype=None):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model =d_model
        weight = torch.empty(vocab_size, d_model, device=device, dtype=dtype)
        nn.init.trunc_normal_(weight, mean=0.0, std=1.0, a=-3.0, b=3.0)
        self.weight = nn.Parameter(weight)

    def forward(self, token_ids):
        return self.weight[token_ids]
class RMSNorm(nn.Module):
    def __init__(self, d_model,eps=1e-5,device=None, dtype=None):
        super(RMSNorm, self).__init__()
        self.eps = eps
        self.weight=nn.Parameter(torch.ones(d_model,device=device, dtype=dtype))
    def forward(self, x):
        input_type=x.dtype
        x=x.to(torch.float32)
        mean_square=x.square().mean(dim=-1,keepdim=True)
        rms=(mean_square+self.eps).sqrt()
        result=(x/rms)*self.weight
        return result.to(input_type)
def silu(x):
    sigmoid_x = torch.sigmoid(x)
    return x * sigmoid_x
class SwiGLU(nn.Module):
    def __init__(self,d_model,d_ff):
        super().__init__()
        self.w1 = Linear(d_model, d_ff)
        self.w2 = Linear(d_ff, d_model)
        self.w3 = Linear(d_model, d_ff)
    def forward(self, x):
        silu_x = silu(self.w1(x))
        silu_x1=self.w3(x)
        silu_x2= silu_x*silu_x1
        return self.w2(silu_x2)

if __name__ == "__main__":
    layer=Linear(3, 2)
    RMS=RMSNorm(3,eps=1e-5)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1., 0., 2.], [0., 1., -1.]]))
    x=torch.tensor([[1.,2.,3.],[1.,2.,3.]])
    print(layer(x).tolist())
    print(RMS(x).tolist())
    batch=torch.randn(2,4,3)
    print("Batch output shape:", tuple(layer(batch).shape))
    print("Batch output shape:", tuple(RMS(batch).shape))
    silu_input = torch.tensor([0.0, 2.0])
    expected = torch.tensor([0.0, 1.761594])
    actual = silu(silu_input)

    print(actual)
    assert torch.allclose(actual, expected)
    print("SiLU test passed")
