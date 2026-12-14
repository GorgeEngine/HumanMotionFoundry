$ProjectRoot = Split-Path -Parent $PSScriptRoot
$RetargetedDir = Join-Path $ProjectRoot "Retargeted"
if (-not (Test-Path -Path $RetargetedDir -PathType Container)) {
    Write-Warning "The 'Retargeted' directory was not found at '$RetargetedDir'. Please run the retargeting script first."
    exit 1
}

$Master = Join-Path $RetargetedDir "Blender\HMF_YBot_Batch_Retargeted.blend"
$Extractor = Join-Path $ProjectRoot "Extractor\hmf_feature_extractor.py"
$Log = Join-Path $RetargetedDir "extractor.log"

& blender --background $Master --python $Extractor 2>&1 |
    Tee-Object -FilePath $Log
    
$BlenderExitCode = $LASTEXITCODE
if ($BlenderExitCode -ne 0) {
    throw "Feature extraction failed. Check the log."
}
