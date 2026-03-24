from Diffusion.Train import train, eval

#0是黑色1是白色 白色是农田
def main(model_config = None):
    modelConfig = {
        "state": "eval", # or eval train
        "epoch": 300,
        "batch_size": 40,
        "T": 1000,
        "channel": 128,
        "channel_mult": [1, 2, 3, 4],
        "attn": [2],
        "num_res_blocks": 2,
        "dropout": 0.15,
        "lr": 1e-4,
        "multiplier": 2.,
        "beta_1": 1e-4,
        "beta_T": 0.02,
      #  "img_size": 128,
        "grad_clip": 1.,
        "device": "cuda:0", ### MAKE SURE YOU HAVE A GPU !!!
        "training_load_weight": None,
        #"save_weight_dir": "./Checkpoints/",
        "save_weight_dir": "./WHUMSE/",
        "test_load_weight": "ckpt_299_.pt",
        "sampled_dir": "./WHUMSEdate/",  #SampledImgs
        "sampledNoisyImgName": "NoisyNoGuidenceImgs.png",
        "sampledImgName": "SampledNoGuidenceImgs.png",
        "nrow": 8
        }
    if model_config is not None:
        modelConfig = model_config
    if modelConfig["state"] == "train":
        train(modelConfig)
    else:
        eval(modelConfig)


if __name__ == '__main__':
    main()
