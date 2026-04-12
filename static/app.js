document.addEventListener('DOMContentLoaded', () => {
    let stepsData = [];
    let currentStep = 0;
    let currentVariant = 'self_bidirectional';

    const btnNext = document.getElementById('btn-next');
    const btnPrev = document.getElementById('btn-prev');
    const stepNum = document.getElementById('step-num');
    const stepTotal = document.getElementById('step-total');
    const stepTitle = document.getElementById('step-title');
    const stepText = document.getElementById('step-text');
    const stepRationale = document.getElementById('step-rationale');
    const stepRationaleBlock = document.getElementById('step-rationale-block');
    const stepFormula = document.getElementById('step-formula');
    const canvas = document.getElementById('canvas');
    
    // Metrics DOM
    const metStepMemVal = document.getElementById('metric-step-mem-val');
    const metStepMemEq = document.getElementById('metric-step-mem-eq');
    const metStepFlopsVal = document.getElementById('metric-step-flops-val');
    const metStepFlopsEq = document.getElementById('metric-step-flops-eq');
    const metStepKvVal = document.getElementById('metric-step-kv-val');
    const metStepKvEq = document.getElementById('metric-step-kv-eq');
    
    // Variant buttons — use data-variant attributes instead of fragile string matching
    const variantBtns = document.querySelectorAll('.variants button[data-variant]');
    
    variantBtns.forEach(btn => {
        btn.addEventListener('click', (e) => {
            variantBtns.forEach(b => b.classList.remove('active'));
            e.target.classList.add('active');
            currentVariant = e.target.dataset.variant;
            fetchData();
        });
    });

    // Keyboard navigation (←/→ arrow keys)
    document.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowRight' || e.key === ' ') {
            e.preventDefault();
            if (!btnNext.disabled) btnNext.click();
        } else if (e.key === 'ArrowLeft') {
            e.preventDefault();
            if (!btnPrev.disabled) btnPrev.click();
        }
    });

    function fetchData() {
        // Reset state
        stepsData = [];
        currentStep = 0;
        btnNext.disabled = true;
        btnPrev.disabled = true;
        canvas.innerHTML = '<div class="waiting">Loading architecture...</div>';
        
        fetch(`/api/attention/${currentVariant}.json`)
            .then(r => r.ok ? r : fetch(`/api/attention/${currentVariant}`))  // fallback for Flask dev
            .then(response => {
                if (!response.ok) {
                    throw new Error(`Server error: ${response.status}`);
                }
                return response.json();
            })
            .then(data => {
                stepsData = data.steps;
                resetToInitial();
                btnNext.disabled = false;
            })
            .catch(err => {
                canvas.innerHTML = `<div class="error-msg">Failed to load: ${err.message}</div>`;
                stepText.innerText = 'Error loading architecture. Try again.';
                console.error('Fetch error:', err);
            });
    }

    function resetToInitial() {
        stepText.innerText = "Architecture loaded. Click Next or press →.";
        stepTitle.innerText = "Initialization";
        stepNum.innerText = "0";
        stepTotal.innerText = ` / ${stepsData.length}`;
        stepRationaleBlock.style.display = 'none';
        stepFormula.innerHTML = "$$\\text{Ready}$$";

        canvas.innerHTML = '<div class="waiting">Click Next to start simulation...</div>';
        
        // Reset metrics
        metStepMemVal.innerText = "0 elements";
        metStepMemEq.innerHTML = "$$O(1)$$";
        metStepFlopsVal.innerText = "0 ops";
        metStepFlopsEq.innerHTML = "$$O(1)$$";
        metStepKvVal.innerText = "0 elements";
        metStepKvEq.innerHTML = "$$O(1)$$";

        typesetMath();
    }

    // Initial fetch
    fetchData();

    btnNext.addEventListener('click', () => {
        if (currentStep < stepsData.length) {
            updateStep(currentStep);
            currentStep++;
            btnPrev.disabled = false;
        }
        if (currentStep === stepsData.length) {
            btnNext.disabled = true;
        }
    });

    btnPrev.addEventListener('click', () => {
        if (currentStep > 1) {
            currentStep--;
            updateStep(currentStep - 1);
            btnNext.disabled = false;
        } else if (currentStep === 1) {
            currentStep--;
            btnPrev.disabled = true;
            btnNext.disabled = false;
            updateStep(-1);
        }
    });

    function updateStep(index) {
        if (index === -1) {
            resetToInitial();
            return;
        }
        
        const step = stepsData[index];
        stepNum.innerText = index + 1;
        stepTotal.innerText = ` / ${stepsData.length}`;
        stepTitle.innerText = step.title;
        stepText.innerText = step.text;
        
        if (step.rationale) {
            stepRationale.innerText = step.rationale;
            stepRationaleBlock.style.display = 'block';
        } else {
            stepRationaleBlock.style.display = 'none';
        }

        stepFormula.innerHTML = step.formula;

        // Populate metrics
        const currM = step.metrics || {
            memory: {val: 0, eq: "O(1)"}, 
            compute: {val: 0, eq: "O(1)"}, 
            kv_cache: {val: 0, eq: "O(1)"}
        };
        
        metStepMemVal.innerText = (typeof currM.memory === 'object' ? currM.memory.val : currM.memory) + " element(s)";
        metStepFlopsVal.innerText = (typeof currM.compute === 'object' ? currM.compute.val : currM.compute) + " op(s)";
        metStepKvVal.innerText = (typeof currM.kv_cache === 'object' ? currM.kv_cache.val : currM.kv_cache) + " element(s)";

        metStepMemEq.innerHTML = (typeof currM.memory === 'object' ? "$$" + currM.memory.eq + "$$" : "$$O(d)$$");
        metStepFlopsEq.innerHTML = (typeof currM.compute === 'object' ? "$$" + currM.compute.eq + "$$" : "$$O(T \\cdot d^2)$$");
        metStepKvEq.innerHTML = (typeof currM.kv_cache === 'object' ? "$$" + currM.kv_cache.eq + "$$" : "$$O(1)$$");

        // Render matrix visualization
        canvas.innerHTML = '';
        const visContainer = document.createElement('div');
        visContainer.className = 'vis-container';
        
        step.elements.forEach(el => {
            if (el.type === 'matrix') {
                visContainer.appendChild(createMatrix(el.data, el.label));
            } else if (el.type === 'operator') {
                visContainer.appendChild(createOperator(el.value));
            }
        });
        
        canvas.appendChild(visContainer);
        
        // Single MathJax typeset call after all DOM mutations are complete
        typesetMath();
    }

    /** Typeset all MathJax on the page — called once per step update. */
    function typesetMath() {
        if (window.MathJax && MathJax.typesetPromise) {
            MathJax.typesetPromise().catch(err => console.warn('MathJax error:', err));
        }
    }

    // --- GENERIC RENDER HELPERS ---

    function createMatrix(data, label) {
        const wrapper = document.createElement('div');
        wrapper.className = 'matrix-wrapper';
        
        const labelEl = document.createElement('div');
        labelEl.className = 'matrix-label';
        labelEl.innerText = label;
        wrapper.appendChild(labelEl);

        const matEl = document.createElement('div');
        matEl.className = 'matrix';
        const rows = data.length;
        const cols = data[0].length;
        matEl.style.gridTemplateColumns = `repeat(${cols}, 1fr)`;

        for (let r = 0; r < rows; r++) {
            for (let c = 0; c < cols; c++) {
                const cell = document.createElement('div');
                cell.className = 'cell';
                cell.innerText = data[r][c];
                matEl.appendChild(cell);
            }
        }
        wrapper.appendChild(matEl);
        return wrapper;
    }

    function createOperator(char) {
        const el = document.createElement('div');
        el.className = 'operator';
        el.innerText = char;
        return el;
    }
});
