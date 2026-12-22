param(
    [Parameter(Mandatory = $true)][string]$Docx,
    [string]$Pdf = ""
)

# Update all fields (including the TOC field) in a DOCX using local Microsoft Word.
# Prints PAGES=<n> and TOCS=<n> on success. ASCII-only script (no BOM issues on PS 5.1).

$ErrorActionPreference = "Stop"
$word = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $doc = $word.Documents.Open($Docx, $false, $false)
    $doc.Fields.Update() | Out-Null
    $count = $doc.TablesOfContents.Count
    for ($i = 1; $i -le $count; $i++) {
        $doc.TablesOfContents.Item($i).Update()
    }
    $doc.Repaginate()
    $pages = $doc.ComputeStatistics(2)   # wdStatisticPages
    $doc.Save()
    if ($Pdf -ne "") {
        $doc.ExportAsFixedFormat($Pdf, 17)   # wdExportFormatPDF
    }
    $doc.Close($false)
    Write-Output ("PAGES=" + $pages)
    Write-Output ("TOCS=" + $count)
}
finally {
    if ($word -ne $null) {
        try { $word.Quit() } catch { }
    }
}
