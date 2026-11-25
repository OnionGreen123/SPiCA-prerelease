import unittest
import torch
import test_baseline

class DecoderInjectionTests(unittest.TestCase):
    def test_decoder_injection_keeps_output_and_gradient(self):
        result=[]
        for custom in (False,True):
            p,r=test_baseline.NativeTests().runtime(True)
            calls=[]
            if custom:
                def decode(latent):
                    calls.append(1)
                    return p.vae.decode([latent])[0]
                r.decode_fn=decode
            image=torch.full((3,2,2),.4,requires_grad=True)
            video=r(image,'source',1234)
            gradient,=torch.autograd.grad(video[:,1:].square().mean(),image)
            if custom:self.assertEqual(calls,[1])
            result.append((video.detach(),gradient))
        torch.testing.assert_close(result[0][0],result[1][0])
        torch.testing.assert_close(result[0][1],result[1][1])
