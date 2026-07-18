# Setup script for online LLM query parsing
# Run in PowerShell: .\setup_online_llm.ps1

Write-Host "`n============================================" -ForegroundColor Cyan
Write-Host "  Online LLM Setup for Fast Query Parsing" -ForegroundColor Cyan
Write-Host "============================================`n" -ForegroundColor Cyan

Write-Host "This will set up fast online LLM for query parsing (0.5-2s instead of 2+ minutes)`n" -ForegroundColor Yellow

# Step 1: Choose provider
Write-Host "[Step 1/4] Choose LLM Provider:" -ForegroundColor Green
Write-Host "  1. Groq (RECOMMENDED - Fastest, FREE)" -ForegroundColor White
Write-Host "  2. OpenAI (gpt-3.5-turbo)" -ForegroundColor White
Write-Host "  3. Skip (use regex fallback)" -ForegroundColor DarkGray

$choice = Read-Host "`nEnter choice (1-3)"

if ($choice -eq "3") {
    Write-Host "`nSkipping online LLM setup. Using regex parser (less accurate)" -ForegroundColor Yellow
    exit 0
}

$provider = if ($choice -eq "2") { "openai" } else { "groq" }
$envVar = if ($choice -eq "2") { "OPENAI_API_KEY" } else { "GROQ_API_KEY" }
$signupUrl = if ($choice -eq "2") { "https://platform.openai.com" } else { "https://console.groq.com" }

Write-Host "`nSelected: $provider" -ForegroundColor Cyan

# Step 2: Install package
Write-Host "`n[Step 2/4] Installing Python package..." -ForegroundColor Green
try {
    pip install $provider --quiet
    Write-Host "  ✓ Package installed successfully" -ForegroundColor Green
} catch {
    Write-Host "  ✗ Failed to install package" -ForegroundColor Red
    Write-Host "  Run manually: pip install $provider" -ForegroundColor Yellow
}

# Step 3: Get API key
Write-Host "`n[Step 3/4] API Key Setup:" -ForegroundColor Green
Write-Host "  1. Go to: $signupUrl" -ForegroundColor White
Write-Host "  2. Sign up (free for Groq)" -ForegroundColor White
Write-Host "  3. Create API key" -ForegroundColor White
Write-Host "  4. Copy the key`n" -ForegroundColor White

$apiKey = Read-Host "Paste your API key here (or press Enter to skip)"

if ($apiKey) {
    # Set environment variable for current session
    [Environment]::SetEnvironmentVariable($envVar, $apiKey, "Process")
    Write-Host "  ✓ API key set for current session" -ForegroundColor Green
    
    # Optionally set permanently
    $permanent = Read-Host "`nSet API key permanently for this user? (y/n)"
    if ($permanent -eq "y") {
        [Environment]::SetEnvironmentVariable($envVar, $apiKey, "User")
        Write-Host "  ✓ API key saved permanently" -ForegroundColor Green
    }
} else {
    Write-Host "  ⚠ Skipped. Set manually later:" -ForegroundColor Yellow
    Write-Host "    `$env:$envVar = `"your_key_here`"`n" -ForegroundColor Gray
}

# Step 4: Verify config
Write-Host "`n[Step 4/4] Checking configuration..." -ForegroundColor Green

$configPath = "configs\config.yaml"
if (Test-Path $configPath) {
    $config = Get-Content $configPath -Raw
    
    if ($config -match "query_parser:\s*`"online`"") {
        Write-Host "  ✓ Config already set to use online LLM" -ForegroundColor Green
    } else {
        Write-Host "  ⚠ Config may need update" -ForegroundColor Yellow
        Write-Host "    Ensure config.yaml has:" -ForegroundColor Gray
        Write-Host "      query_parser: `"online`"" -ForegroundColor Gray
        Write-Host "      online_llm_provider: `"$provider`"`n" -ForegroundColor Gray
    }
} else {
    Write-Host "  ⚠ config.yaml not found" -ForegroundColor Yellow
}

# Summary
Write-Host "`n============================================" -ForegroundColor Cyan
Write-Host "  Setup Complete!" -ForegroundColor Cyan
Write-Host "============================================`n" -ForegroundColor Cyan

if ($apiKey) {
    Write-Host "✅ You're ready to go!`n" -ForegroundColor Green
    Write-Host "Next steps:" -ForegroundColor White
    Write-Host "  1. Run: python run_ui.py" -ForegroundColor White
    Write-Host "  2. Query should complete in ~25 seconds`n" -ForegroundColor White
} else {
    Write-Host "⚠ Almost there!`n" -ForegroundColor Yellow
    Write-Host "Before running UI, set your API key:" -ForegroundColor White
    Write-Host "  `$env:$envVar = `"your_key_here`"`n" -ForegroundColor Gray
}

Write-Host "Expected performance:" -ForegroundColor Cyan
Write-Host "  • Query parsing: 0.5-2 seconds (was 150s!)" -ForegroundColor White
Write-Host "  • Image reranking: 18-24 seconds" -ForegroundColor White
Write-Host "  • Total: ~25 seconds ⚡`n" -ForegroundColor Green
