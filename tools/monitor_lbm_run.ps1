param(
    [Parameter(Mandatory = $true)]
    [int]$RunPid,

    [Parameter(Mandatory = $true)]
    [string]$ResultDir,

    [string]$LogName = "watchdog.log",
    [int]$PollSeconds = 60,
    [double]$MaxMassDrift = 0.25,
    [double]$MaxEnergyDrift = 0.35,
    [double]$MaxMach = 2.0,
    [int]$MaxSupersonicCells = 1000,
    [double]$MaxPiHighpass = 100.0,
    [double]$MinDensity = 0.011
)

$ErrorActionPreference = "SilentlyContinue"

if (!(Test-Path -LiteralPath $ResultDir)) {
    New-Item -ItemType Directory -Path $ResultDir -Force | Out-Null
}

$logPath = Join-Path $ResultDir $LogName
$pidFile = Join-Path $ResultDir ($LogName -replace "\.log$", "_pid.txt")

function Write-WatchLog([string]$Message) {
    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "$stamp $Message" | Add-Content -LiteralPath $logPath
}

function Get-RunProcess {
    Get-CimInstance Win32_Process -Filter "ProcessId=$RunPid"
}

function Latest-CsvRow([string]$Path) {
    if (!(Test-Path -LiteralPath $Path)) { return $null }
    $rows = Import-Csv -LiteralPath $Path
    if ($null -eq $rows -or $rows.Count -eq 0) { return $null }
    return $rows[-1]
}

function Numeric-OrZero($Value) {
    if ($null -eq $Value -or $Value -eq "") { return 0.0 }
    return [double]$Value
}

function Max-LevelValue($Row, [string]$Prefix) {
    $maxValue = 0.0
    foreach ($prop in $Row.PSObject.Properties) {
        if ($prop.Name -match "^$Prefix`_L\d+$") {
            $maxValue = [Math]::Max($maxValue, (Numeric-OrZero $prop.Value))
        }
    }
    return $maxValue
}

function Sum-LevelValue($Row, [string]$Prefix) {
    $sumValue = 0
    foreach ($prop in $Row.PSObject.Properties) {
        if ($prop.Name -match "^$Prefix`_L\d+$") {
            $sumValue += [int](Numeric-OrZero $prop.Value)
        }
    }
    return $sumValue
}

$proc0 = Get-RunProcess
if ($null -eq $proc0) {
    Write-WatchLog "START aborted: PID $RunPid is not running."
    exit 0
}

$initialCreation = $proc0.CreationDate
$initialCommand = $proc0.CommandLine
$PID | Set-Content -LiteralPath $pidFile
Write-WatchLog "START monitoring PID=$RunPid created=$initialCreation command=$initialCommand"

$lastAuditStep = ""
$lastConvStep = ""
$auditPath = Join-Path $ResultDir "compressible_audit_history.csv"
$convPath = Join-Path $ResultDir "convergence.csv"
$hpPath = Join-Path $ResultDir "amr_highpass_history.csv"

while ($true) {
    Start-Sleep -Seconds $PollSeconds

    $proc = Get-RunProcess
    if ($null -eq $proc) {
        Write-WatchLog "STOP monitor: PID $RunPid is no longer running."
        exit 0
    }
    if ($proc.CreationDate -ne $initialCreation) {
        Write-WatchLog "STOP monitor: PID $RunPid was reused; creation changed to $($proc.CreationDate)."
        exit 0
    }

    $audit = Latest-CsvRow $auditPath
    $conv = Latest-CsvRow $convPath

    if ($null -ne $audit -and $audit.step -ne $lastAuditStep) {
        $lastAuditStep = $audit.step
        $mass = Numeric-OrZero $audit.mass_drift_rel
        $energy = Numeric-OrZero $audit.energy_drift_rel
        $maMax = Max-LevelValue $audit "ma_max"
        $nSuper = Sum-LevelValue $audit "n_supersonic"

        $piMax = 0.0
        if (Test-Path -LiteralPath $hpPath) {
            $hpRows = Import-Csv -LiteralPath $hpPath
            if ($null -ne $hpRows) {
                foreach ($hp in ($hpRows | Where-Object { $_.step -eq $audit.step })) {
                    $piMax = [Math]::Max($piMax, (Numeric-OrZero $hp.pi_max_all))
                }
            }
        }

        Write-WatchLog ("AUDIT step={0} mass={1:E3} energy={2:E3} MaMax={3:E3} nSuper={4} PiMax={5:E3}" -f $audit.step, $mass, $energy, $maMax, $nSuper, $piMax)

        $hardFailure = ($mass -gt $MaxMassDrift) -or
                       ($energy -gt $MaxEnergyDrift) -or
                       ($maMax -gt $MaxMach) -or
                       ($nSuper -gt $MaxSupersonicCells) -or
                       ($piMax -gt $MaxPiHighpass)
        if ($hardFailure) {
            Write-WatchLog "HARD FAILURE: stopping only PID $RunPid."
            Stop-Process -Id $RunPid -Force
            exit 2
        }
    }

    if ($null -ne $conv -and $conv.Step -ne $lastConvStep) {
        $lastConvStep = $conv.Step
        $rhoMin = Numeric-OrZero $conv.Rho_min
        Write-WatchLog ("CONV step={0} rhoMin={1:E3} uIn={2} Cd={3} Cl={4}" -f $conv.Step, $rhoMin, $conv.u_inlet_lattice, $conv.Cd, $conv.Cl)
        if ($rhoMin -le $MinDensity) {
            Write-WatchLog "HARD FAILURE: density floor reached; stopping only PID $RunPid."
            Stop-Process -Id $RunPid -Force
            exit 3
        }
    }
}
