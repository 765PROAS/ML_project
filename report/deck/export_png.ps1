# PowerPoint 로 PPT 를 열어 슬라이드별 PNG(시각 점검용)와, 선택적으로 PDF(GitHub 열람용)로 내보내기.
# PowerPoint 가 열지 못하면 파일 손상으로 보고 실패한다.
#   powershell -File export_png.ps1 -Src <pptx> -Out <PNG 폴더> [-Pdf <pdf 경로>]
param([Parameter(Mandatory = $true)][string]$Src, [string]$Out = "", [string]$Pdf = "")
$pp = New-Object -ComObject PowerPoint.Application
try {
  $pres = $pp.Presentations.Open((Resolve-Path $Src).Path, $true, $false, $false)
  if ($Out) {
    if (Test-Path $Out) { Remove-Item -Recurse -Force $Out -Confirm:$false }
    New-Item -ItemType Directory -Force $Out | Out-Null
    foreach ($s in $pres.Slides) { $s.Export((Join-Path $Out ("slide-{0:D2}.png" -f $s.SlideIndex)), "PNG", 1600, 900) }
    "PNG $($pres.Slides.Count)장 -> $Out"
  }
  if ($Pdf) {
    $full = [System.IO.Path]::GetFullPath($Pdf)
    $pres.SaveAs($full, 32)   # 32 = ppSaveAsPDF
    "PDF -> $full"
  }
  $pres.Close()
} catch { "오류: $($_.Exception.Message)"; exit 1 } finally { $pp.Quit() }
