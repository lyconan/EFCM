CUDA_VISIBLE_DEVICES=4 python train_end2end.py --exp_code 'FT_Camelyon16_res50' --k_start 0 --k_end 5 --bag_size 512 --data_root_dir './data_feat/Camel16_ostu_top512_vib'


CUDA_VISIBLE_DEVICES=0 python train_end2end.py --exp_code 'FT_tcga_res50' --k_start 0 --k_end 1 --bag_size 512 --data_root_dir './data_feat/tcga/data_imgs'

CUDA_VISIBLE_DEVICES=1 python train_end2end_de.py --exp_code 'FT_tcga_res50_de' --k_start 0 --k_end 1 --bag_size 512 --data_root_dir './data_feat/tcga/data_h5'

CUDA_VISIBLE_DEVICES=2 python train_end2end_kd.py --exp_code 'FT_tcga_res50_kd' --k_start 0 --k_end 1 --bag_size 512 --data_root_dir './data_feat/tcga/data_imgs'

CUDA_VISIBLE_DEVICES=1 python train_end2end_de_pafn.py --exp_code 'FT_tcga_res50_de_pafn' --k_start 0 --k_end 1 --bag_size 512 --data_root_dir './data_feat/tcga/data_h5'

CUDA_VISIBLE_DEVICES=0 python train_end2end_de_pafn.py --exp_code 'FT_tcga_res50_de_pafn_lessdata100' --k_start 0 --k_end 1 --bag_size 512 --data_root_dir './data_feat/tcga/data_h5'

CUDA_VISIBLE_DEVICES=1 python train_end2end_kd_v10.py --exp_code 'FT_tcga_stkd_v10' --k_start 0 --k_end 1 --bag_size 512 --data_root_dir './data_feat/tcga/data_imgs'


CUDA_VISIBLE_DEVICES=1 python train_end2end_de_pafn_panda.py --exp_code 'FT_tcga_res50_de_pafn_transfer_panda' --k_start 0 --k_end 1 --bag_size 64 --data_root_dir './data_feat/panda/data_h5'

CUDA_VISIBLE_DEVICES=0 python train_end2end_kd_panda.py --exp_code 'FT_panda_res50_kd' --k_start 0 --k_end 1 --bag_size 64 --data_root_dir './data_feat/panda/data_imgs'

CUDA_VISIBLE_DEVICES=1 python train_end2end_de_atn_panda.py --exp_code 'FT_panda_res50_de_atn' --k_start 0 --k_end 1 --bag_size 64 --data_root_dir './data_feat/panda/data_h5'


CUDA_VISIBLE_DEVICES=2 python train_end2end_kd_v10_camelyon.py --exp_code 'FT_camelyon_kd_v10_transfer_new' --k_start 0 --k_end 1 --bag_size 512 --data_root_dir './data_feat/camelyon/data_imgs'



CUDA_VISIBLE_DEVICES=0 python train_end2end_kd.py --exp_code 'FT_tcga_stkd_transfer_from_P' --k_start 0 --k_end 1 --bag_size 512 --data_root_dir './data_feat/tcga/data_imgs'

CUDA_VISIBLE_DEVICES=1 python train_end2end_kd_v10.py --exp_code 'FT_tcga_stkd_v10_transfer_from_P' --k_start 0 --k_end 1 --bag_size 512 --data_root_dir './data_feat/tcga/data_imgs'


CUDA_VISIBLE_DEVICES=0 python train_end2end_kd_v10_brca.py --exp_code 'FT_brca_stkd_v10' --k_start 0 --k_end 1 --bag_size 256 --data_root_dir './data_feat/brca/data_imgs'

CUDA_VISIBLE_DEVICES=1 python train_end2end_kd_v10.py --exp_code 'FT_tcga_stkd_v10_transfer_from_B' --k_start 0 --k_end 1 --bag_size 512 --data_root_dir './data_feat/tcga/data_imgs'

CUDA_VISIBLE_DEVICES=0 python train_end2end_kd_v10_panda.py --exp_code 'FT_panda_stkd_v10_transfer_from_B' --k_start 0 --k_end 1 --bag_size 64 --data_root_dir './data_feat/panda/data_imgs'

CUDA_VISIBLE_DEVICES=2 python train_end2end_kd_brca.py --exp_code 'FT_brca_stkd' --k_start 0 --k_end 1 --bag_size 256 --data_root_dir './data_feat/brca/data_imgs'


CUDA_VISIBLE_DEVICES=1 python train_end2end_kd.py --exp_code 'FT_tcga_stkd_transfer_from_P' --backbone_lr 1e-6 --k_start 0 --k_end 1 --bag_size 496 --data_root_dir './data_feat/tcga_new/data_imgs'

CUDA_VISIBLE_DEVICES=0 python train_end2end_kd_v10_brca.py --exp_code 'FT_brca_stkd_v10_transfer_from_P' --backbone_lr 1e-6 --k_start 0 --k_end 1 --bag_size 256 --data_root_dir './data_feat/brca/data_imgs'

CUDA_VISIBLE_DEVICES=0 python train_end2end_kd_brca.py --exp_code 'FT_brca_stkd_transfer_from_P' --backbone_lr 1e-6 --k_start 0 --k_end 1 --bag_size 256 --data_root_dir './data_feat/brca/data_imgs'

CUDA_VISIBLE_DEVICES=1 python train_end2end_kd_v10_panda.py --exp_code 'FT_panda_stkd_v10_newnew' --backbone_lr 1e-6 --k_start 0 --k_end 1 --bag_size 64 --data_root_dir './data_feat/panda_new/data_imgs'


