CUDA_VISIBLE_DEVICES=0 python train_stage1.py --exp_code 'clam_cam16_res50_ostu_init'


CUDA_VISIBLE_DEVICES=0 python train_stage1.py --exp_code 'clam_cam16_res50_ostu_init'

CUDA_VISIBLE_DEVICES=1 python train_stage1.py --exp_code 'nsclc_res50_FT'

CUDA_VISIBLE_DEVICES=1 python train_stage1.py --exp_code 'nsclc_res50_FT_depafn'

CUDA_VISIBLE_DEVICES=2 python train_stage1.py --exp_code 'nsclc_dino_v2'

echo "CUDA_VISIBLE_DEVICES=2 python train_stage1_kd.py --exp_code 'nsclc_vitnrp'" | at now + 1 minutes

echo "CUDA_VISIBLE_DEVICES=2 python train_stage1_kd.py --exp_code 'nsclc_stkd'" | at now + 1 minutes

echo "CUDA_VISIBLE_DEVICES=1 python train_stage1_kd.py --exp_code 'nsclc_stkd_v10'" | at now + 1 minutes

echo "CUDA_VISIBLE_DEVICES=1 python train_stage1.py --exp_code 'nsclc_res50'" | at now + 1 minutes

echo "CUDA_VISIBLE_DEVICES=0 python train_stage1.py --exp_code 'nsclc_res50_FT'" | at now + 4 hour


CUDA_VISIBLE_DEVICES=1 python train_stage1_panda.py --exp_code 'panda_transfer_FT_depafn'

CUDA_VISIBLE_DEVICES=1 python train_stage1_camelyon.py --exp_code 'camelyon_vitnrp'

CUDA_VISIBLE_DEVICES=0 python train_stage1_panda_kd.py --exp_code 'panda_stkd_v10'



CUDA_VISIBLE_DEVICES=2 python train_stage1.py --exp_code 'nsclc_depafn'

echo "CUDA_VISIBLE_DEVICES=0 python train_stage1_kd.py --exp_code 'nsclc_FT_stkd_v10'" | at now + 4 hour

echo "CUDA_VISIBLE_DEVICES=1 python train_stage1_camelyon_kd.py --exp_code 'camelyon_FT_stkd_v10_transfer'" | at now + 3 hour


CUDA_VISIBLE_DEVICES=1 python train_stage1_brca_kd.py --exp_code 'brca_vitnrp'
echo "CUDA_VISIBLE_DEVICES=2 python train_stage1_brca_kd.py --exp_code 'brca_FT_stkd_v10_transfer'" | at now + 4 hour


CUDA_VISIBLE_DEVICES=2 python train_stage1_kd.py --exp_code 'nsclc_FT_stkd_transfer_from_P'

CUDA_VISIBLE_DEVICES=2 python train_stage1_brca_kd.py --exp_code 'brca_stkd'

echo "CUDA_VISIBLE_DEVICES=1 python train_stage1_brca_kd.py --exp_code 'brca_FT_stkd_v10_transfer_from_P_newnew'" | at now + 120 minutes

CUDA_VISIBLE_DEVICES=2 python train_stage1_kd.py --exp_code 'nsclc_FT_stkd_v10_transfer_from_B'

CUDA_VISIBLE_DEVICES=1 python train_stage1_panda_kd.py --exp_code 'panda_stkd_v10_transfer_from_B'