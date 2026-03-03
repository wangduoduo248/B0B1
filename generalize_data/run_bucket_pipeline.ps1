$py = "D:\conda_envs\mismatch_exp_d\python.exe"
$script = "E:\B0B1\data\generate_bucket_pipeline.py"

$dataRoot = "E:\B0B1\data\datasets"
$outRoot  = "E:\B0B1\data\bucket_out"

# 主实验只跑 1024/2048
$Ks = @(1024, 2048)
$scatters = @("weak","medium","strong")

# 论文友好四档
$noises = @("clean","noisy_low","noisy_mid","noisy_high")

# 选择数据集：mnist / cifar10 / cifar100 / tiny
$dataset = "mnist"

# 是否保存 B+ B-（建议保存，方便后续差分策略/漂移分析）
$savePair = $true

foreach ($K in $Ks) {
  foreach ($s in $scatters) {
    foreach ($nz in $noises) {

      $illum = "E:\B0B1\data\scattered_illum_out\$K\$s\scattered_illumination_symm.npz"

      Write-Host "=== RUN dataset=$dataset K=$K scatter=$s noise=$nz ==="
      if ($savePair) {
        & $py $script --dataset $dataset `
          --data_root $dataRoot `
          --out_root $outRoot `
          --illum_npz $illum `
          --K $K `
          --scatter_tag $s `
          --noise $nz `
          --save_pair `
          --batch_size 64 `
          --num_workers 2 `
          --shard_size 2000
      } else {
        & $py $script --dataset $dataset `
          --data_root $dataRoot `
          --out_root $outRoot `
          --illum_npz $illum `
          --K $K `
          --scatter_tag $s `
          --noise $nz `
          --batch_size 64 `
          --num_workers 2 `
          --shard_size 2000
      }

    }
  }
}
