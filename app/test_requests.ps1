# Test requests for the car API (Task 4).
# Start the container first:
#   docker run -d --name car-api -p 5000:5000 ai305-car-api
# Then run from the project folder:
#   powershell -ExecutionPolicy Bypass -File app\test_requests.ps1

$BaseUrl = "http://localhost:5000"
$ModelDir = Join-Path $PSScriptRoot "..\models"

# Example inputs come from the info files written by the notebooks
$regressorInfo = Get-Content (Join-Path $ModelDir "regressor_info.json") -Raw | ConvertFrom-Json
$classifierInfo = Get-Content (Join-Path $ModelDir "classifier_info.json") -Raw | ConvertFrom-Json
$priceExample = $regressorInfo.example_input | ConvertTo-Json -Compress
$optionsExample = $classifierInfo.Options.example_input | ConvertTo-Json -Compress

function Send-Request {
    param([string]$Title, [string]$Method, [string]$Path, [string]$Body)
    Write-Host "`n=== $Title ===" -ForegroundColor Cyan
    Write-Host "$Method $Path"
    if ($Body) { Write-Host "Body: $Body" }
    try {
        if ($Body) {
            $response = Invoke-RestMethod -Method $Method -Uri "$BaseUrl$Path" `
                -ContentType "application/json" -Body $Body
        } else {
            $response = Invoke-RestMethod -Method $Method -Uri "$BaseUrl$Path"
        }
        Write-Host "Status: 200 OK" -ForegroundColor Green
        Write-Host ($response | ConvertTo-Json -Depth 5)
    } catch {
        # Invoke-RestMethod throws on 4xx/5xx; show the status and the JSON error body
        $status = [int]$_.Exception.Response.StatusCode
        Write-Host "Status: $status" -ForegroundColor Yellow
        Write-Host $_.ErrorDetails.Message
    }
}

# 1. Health check
Send-Request "Health check" "GET" "/health"

# 2. Price prediction with the example from models/regressor_info.json
Send-Request "Predict price (example input)" "POST" "/predict_price" $priceExample

# 3. Options prediction with the example from models/classifier_info.json
#    (Price is null = price not given)
Send-Request "Predict options (example input)" "POST" "/predict_options" $optionsExample

# 4. Bad request: a required field (Make) is missing -> 400
$missingField = $regressorInfo.example_input | Select-Object -Property * -ExcludeProperty Make |
    ConvertTo-Json -Compress
Send-Request "Bad request: missing field" "POST" "/predict_price" $missingField

# 5. Bad request: Year has the wrong type (text instead of a number) -> 400
$wrongType = $regressorInfo.example_input.PSObject.Copy()
$wrongType.Year = "twenty-twelve"
Send-Request "Bad request: wrong type" "POST" "/predict_price" ($wrongType | ConvertTo-Json -Compress)

# 6. Bad request: Price 0 for the classifier (must be null) -> 400
$priceZero = $classifierInfo.Options.example_input.PSObject.Copy()
$priceZero.Price = 0
Send-Request "Bad request: Price 0" "POST" "/predict_options" ($priceZero | ConvertTo-Json -Compress)
