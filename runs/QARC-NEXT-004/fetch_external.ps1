param([Parameter(Mandatory)][string]$External)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
New-Item -ItemType Directory -Path $External, "$External/ast" -Force | Out-Null
$zen = 'https://zenodo.org/records/4060432/files'
$sonyc = 'https://zenodo.org/records/3966543/files'
$ast = 'https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593/resolve/f826b80d28226b62986cc218e5cec390b1096902'
$sources = [ordered]@{
    'fsdrecord' = 'https://zenodo.org/api/records/4060432'
    'ground' = "$zen/FSD50K.ground_truth.zip?download=1"
    'metadata' = "$zen/FSD50K.metadata.zip?download=1"
    'ontology' = 'https://raw.githubusercontent.com/audioset/ontology/d417d32bf59c711abb5910fd2f76a0eb44697991/ontology.json'
    'classindex' = 'https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv'
    'astapi' = 'https://huggingface.co/api/models/MIT/ast-finetuned-audioset-10-10-0.4593/revision/f826b80d28226b62986cc218e5cec390b1096902?blobs=true'
    'ast/config.json' = "$ast/config.json"
    'ast/preprocessor_config.json' = "$ast/preprocessor_config.json"
    'ast/model.safetensors' = "$ast/model.safetensors"
    'ramtags' = 'https://raw.githubusercontent.com/xinyu1205/recognize-anything/7cb804a8609e9f4b1a50b7f31436d2df40bb9481/ram/data/ram_tag_list.txt'
    'sonyc-record' = 'https://zenodo.org/api/records/3966543'
    'sonyc-annotations.csv' = "$sonyc/annotations.csv?download=1"
    'sonyc-dcase-ust-taxonomy.yaml' = "$sonyc/dcase-ust-taxonomy.yaml?download=1"
}
foreach ($name in $sources.Keys) {
    $target = Join-Path $External $name
    if (Test-Path -LiteralPath $target) { throw "Use an empty external directory for this download: $target" }
    curl.exe --fail --silent --show-error --location --retry 1 --max-time 250 --output "$target.part" --write-out "$name HTTP %{http_code} %{size_download}\n" $sources[$name]
    Move-Item -LiteralPath "$target.part" -Destination $target
}
$restricted = @(
    'https://physionet.org/files/mimic-cxr-jpg/2.1.0/IMAGE_FILENAMES',
    'https://miil-public-eu.oss-eu-central-1.aliyuncs.com/model-zoo/ML_Decoder/tresnet_m_open_images_200_groups_86_8.pth'
)
foreach ($url in $restricted) {
    curl.exe --head --silent --show-error --location --max-time 20 --output NUL --write-out "%{http_code} $url\n" $url
}
