document.addEventListener('DOMContentLoaded', function() {
    const form = document.getElementById('visaForm');
    const resultDisplay = document.getElementById('resultDisplay');
    const resultPlaceholder = document.querySelector('.result-placeholder');
    const statusIcon = document.getElementById('statusIcon');
    const statusText = document.getElementById('statusText');
    const riskPercentage = document.getElementById('riskPercentage');
    const gaugeFill = document.getElementById('gaugeFill');
    const riskLevel = document.getElementById('riskLevel');
    const recommendationText = document.getElementById('recommendationText');
    const resetBtn = document.getElementById('resetBtn');
    const predictBtn = document.querySelector('.predict-btn');

    // Form submission
    form.addEventListener('submit', async function(e) {
        e.preventDefault();

        // Show loading state
        predictBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Predicting...';
        predictBtn.classList.add('loading');

        try {
            const formData = new FormData(form);
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const result = await response.json();

            if (result.success) {
                // Hide placeholder, show results
                resultPlaceholder.style.display = 'none';
                resultDisplay.style.display = 'block';

                // Update status
                if (result.status.includes('DENIED')) {
                    statusIcon.innerHTML = '<i class="fas fa-times-circle" style="color: #ef4444;"></i>';
                    statusText.textContent = 'Visa DENIED';
                    statusText.style.color = '#ef4444';
                    statusText.style.backgroundColor = 'rgba(239, 68, 68, 0.1)';
                } else {
                    statusIcon.innerHTML = '<i class="fas fa-check-circle" style="color: #10b981;"></i>';
                    statusText.textContent = 'Visa CERTIFIED';
                    statusText.style.color = '#10b981';
                    statusText.style.backgroundColor = 'rgba(16, 185, 129, 0.1)';
                }

                // Update risk gauge
                const percentage = parseFloat(result.risk_percentage) / 100;
                gaugeFill.style.width = `${percentage * 100}%`;

                // Set gauge color based on risk level
                if (result.risk_level === 'low') {
                    gaugeFill.style.background = 'linear-gradient(90deg, #10b981 0%, #34d399 100%)';
                } else if (result.risk_level === 'medium') {
                    gaugeFill.style.background = 'linear-gradient(90deg, #f59e0b 0%, #fbbf24 100%)';
                } else {
                    gaugeFill.style.background = 'linear-gradient(90deg, #ef4444 0%, #f87171 100%)';
                }

                // Update risk percentage and level
                riskPercentage.textContent = result.risk_percentage;
                riskLevel.textContent = result.risk_text;
                riskLevel.className = `risk-level risk-${result.risk_level}`;

                // Update recommendation
                recommendationText.textContent = result.recommendation;

            } else {
                alert('Error: ' + result.error);
            }

        } catch (error) {
            console.error('Error:', error);
            alert('An error occurred while making the prediction. Please try again.');
        } finally {
            // Reset button state
            predictBtn.innerHTML = '<i class="fas fa-calculator"></i> Predict Visa Outcome';
            predictBtn.classList.remove('loading');
        }
    });

    // Reset button functionality
    resetBtn.addEventListener('click', function() {
        form.reset();
        resultDisplay.style.display = 'none';
        resultPlaceholder.style.display = 'flex';
    });

    // Set default values for testing (optional)
    function setTestValues() {
        document.getElementById('continent').value = 'Asia';
        document.getElementById('education_of_employee').value = "Bachelor's";
        document.getElementById('has_job_experience').value = 'N';
        document.getElementById('requires_job_training').value = 'N';
        document.getElementById('no_of_employees').value = '44444';
        document.getElementById('yr_of_estab').value = '2008';
        document.getElementById('region_of_employment').value = 'West';
        document.getElementById('prevailing_wage').value = '122996.86';
        document.getElementById('unit_of_wage').value = 'Year';
        document.getElementById('full_time_position').value = 'Y';
    }

    // Uncomment to auto-fill test values
    // setTestValues();
});