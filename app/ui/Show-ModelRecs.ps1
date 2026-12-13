<#  Ask the ShopSignal-ALS model API directly for one customer's top-K product IDs (raw JSON, no UI).
    Usage:  .\Show-ModelRecs.ps1 -UserId 515119693        (optional: -K 7)
    The API key is read from the API's private .env (app/serving/shopsignal_recommendation_api/.env) and is never printed.  #>
param([Parameter(Mandatory)][long]$UserId, [ValidateRange(1,20)][int]$K = 7,
      [string]$EnvFile = (Join-Path $PSScriptRoot "..\serving\shopsignal_recommendation_api\.env"),
      [string]$Url = "http://127.0.0.1:8767/recommend")
$ErrorActionPreference = 'Stop'
$key = ((Get-Content -LiteralPath $EnvFile) | Where-Object { $_ -like 'API_KEY=*' } | Select-Object -First 1).Substring(8).Trim()
$body = @{ user_id = $UserId; k = $K } | ConvertTo-Json -Compress
Write-Host "POST $Url  $body" -ForegroundColor Cyan
$r = Invoke-RestMethod -Method Post -Uri $Url -Headers @{ 'X-API-Key' = $key } -ContentType 'application/json' -Body $body
Write-Host "model_id: $($r.model_id)   trial_id: $($r.trial_id)   user_id: $($r.user_id)" -ForegroundColor Green
$r.recommendations | Format-Table rank, product_id, @{ n = 'score'; e = { '{0:N4}' -f $_.score } } -AutoSize
