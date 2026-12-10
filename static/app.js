document.addEventListener('DOMContentLoaded', () => {
    let variantData = null;        // Full JSON payload for current variant
    let stepsData = [];            // Active steps array (single or selected parallelism)
    let currentStep = 0;           // 0 = init, 1..N = step index+1
    let currentVariant = 'self_bidirectional';
    let currentParallelism = 'single'; // single | tp | cp | kvcp | pp | ep | dp_fsdp | compare
    let currentLang = 'en';        // 'en' or 'bn'
    let uiBn = {};                 // Bangla UI translations from API

    // English defaults for static UI text
    const uiEn = {
        title: "Attention Visualizer",
        step: "Step",
        initialization: "Initialization",
        loading: "Loading...",
        rationale_label: "Rationale:",
        step_mem: "Step Mem.",
        step_flops: "Step FLOPs",
        step_cache: "Step Cache",
        step_comm: "Comm.",
        previous: "Previous",
        next: "Next",
        click_next: "Click Next to start simulation...",
        arch_loaded: "Architecture loaded. Click Next or press →.",
        loading_arch: "Loading architecture...",
        error_loading: "Error loading architecture. Try again.",
        elements: "element(s)",
        ops: "op(s)",
        parallelism_label: "Parallelism:",
        par_single: "Single GPU",
        par_tp: "TP",
        par_cp: "CP",
        par_kvcp: "KVCP",
        par_pp: "PP",
        par_ep: "EP",
        par_dp_fsdp: "DP / FSDP",
        par_compare: "Compare All",
        compare_title: "Parallelism Comparison",
        compare_subtitle: "How each distributed parallelism strategy maps onto this attention architecture. Click any card to step through the sharded matrices.",
        compare_explore: "Explore Step-by-Step →",
        sharded_dim: "Sharded Axis",
        per_gpu_kv: "Per-GPU KV Cache",
        collective_comm: "Collective & Comm",
    };

    const PARALLELISM_META = {
        single: { label: "Single GPU", desc: "Unsharded single-device execution." },
        tp: { label: "TP (Tensor Parallel)", desc: "Megatron-LM head & column/row weight sharding across GPUs." },
        cp: { label: "CP (Context Parallel)", desc: "Sequence-axis sharding via Ring Attention, Halo Exchange, Latent Ring, or Prefix Scan." },
        kvcp: { label: "KVCP (KV-Cache Context Parallel)", desc: "Decode-time KV cache sharding across GPUs with broadcast query & online-softmax LSE reduction." },
        pp: { label: "PP (Pipeline Parallel)", desc: "Vertical layer staging across GPUs with P2P residual handoffs & 1F1B micro-batching." },
        ep: { label: "EP (Expert Parallel + Attn)", desc: "MoE Transformer layer: DP-Attention paired with All-to-All Expert FFN routing." },
        dp_fsdp: { label: "DP / FSDP (ZeRO-3)", desc: "Batch sharding + All-Gather / Reduce-Scatter parameter sharding." },
        compare: { label: "Compare All Parallelisms", desc: "Side-by-side scaling comparison across TP, CP, KVCP, PP, EP, and DP/FSDP." },
    };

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
    const langToggle = document.getElementById('lang-toggle');
    const citationsList = document.getElementById('citations-list');

    // Metrics DOM
    const metStepMemVal = document.getElementById('metric-step-mem-val');
    const metStepMemEq = document.getElementById('metric-step-mem-eq');
    const metStepFlopsVal = document.getElementById('metric-step-flops-val');
    const metStepFlopsEq = document.getElementById('metric-step-flops-eq');
    const metStepKvVal = document.getElementById('metric-step-kv-val');
    const metStepKvEq = document.getElementById('metric-step-kv-eq');
    const metKvBox = document.getElementById('metric-kv-box');
    const metCommBox = document.getElementById('metric-comm-box');
    const metStepCommVal = document.getElementById('metric-step-comm-val');
    const metStepCommEq = document.getElementById('metric-step-comm-eq');

    const variantBtns = document.querySelectorAll('.variants button[data-variant]');
    const parPills = document.querySelectorAll('.par-pill[data-parallelism]');

    // Variant selector
    variantBtns.forEach(btn => {
        btn.addEventListener('click', (e) => {
            variantBtns.forEach(b => b.classList.remove('active'));
            e.currentTarget.classList.add('active');
            currentVariant = e.currentTarget.dataset.variant;
            fetchData();
        });
    });

    // Parallelism selector
    parPills.forEach(pill => {
        pill.addEventListener('click', (e) => {
            selectParallelism(e.currentTarget.dataset.parallelism);
        });
    });

    function selectParallelism(mode) {
        currentParallelism = mode;
        parPills.forEach(p => p.classList.toggle('active', p.dataset.parallelism === mode));
        if (!variantData) return;
        applyCurrentMode(mode !== 'single');
    }

    // Language toggle
    langToggle.addEventListener('click', () => {
        currentLang = currentLang === 'en' ? 'bn' : 'en';
        langToggle.classList.toggle('active-bn', currentLang === 'bn');
        langToggle.querySelector('.lang-label').textContent = currentLang === 'bn' ? 'English' : 'বাংলা';
        applyStaticTranslations();
        if (currentParallelism === 'compare') {
            renderCompareDashboard();
        } else if (currentStep > 0 && stepsData.length > 0) {
            updateStep(currentStep - 1);
        } else {
            resetToInitial();
        }
    });

    // Keyboard navigation (←/→ arrow keys)
    document.addEventListener('keydown', (e) => {
        if (e.target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
        if (e.key === 'ArrowRight' || e.key === ' ') {
            e.preventDefault();
            if (!btnNext.disabled) btnNext.click();
        } else if (e.key === 'ArrowLeft') {
            e.preventDefault();
            if (!btnPrev.disabled) btnPrev.click();
        }
    });

    function t(key) {
        if (currentLang === 'bn' && uiBn[key]) return uiBn[key];
        return uiEn[key] || key;
    }

    function stepField(step, field) {
        if (currentLang === 'bn' && step[field + '_bn']) return step[field + '_bn'];
        return step[field] || '';
    }

    // Capture original English text from DOM for data-i18n elements
    const originalEnText = {};
    document.querySelectorAll('[data-i18n]').forEach(el => {
        originalEnText[el.dataset.i18n] = el.textContent;
    });

    function applyStaticTranslations() {
        document.querySelectorAll('[data-i18n]').forEach(el => {
            const key = el.dataset.i18n;
            if (currentLang === 'bn' && uiBn[key]) {
                el.textContent = uiBn[key];
            } else {
                el.textContent = originalEnText[key] || t(key);
            }
        });
    }

    function fetchData() {
        variantData = null;
        stepsData = [];
        currentStep = 0;
        btnNext.disabled = true;
        btnPrev.disabled = true;
        canvas.innerHTML = `<div class="waiting">${t('loading_arch')}</div>`;

        fetch(`api/attention/${currentVariant}.json`)
            .then(r => r.ok ? r : fetch(`/api/attention/${currentVariant}`))
            .then(response => {
                if (!response.ok) {
                    throw new Error(`Server error: ${response.status}`);
                }
                return response.json();
            })
            .then(data => {
                variantData = data;
                if (data.ui_bn) uiBn = data.ui_bn;
                applyStaticTranslations();
                applyCurrentMode(currentParallelism !== 'single');
            })
            .catch(err => {
                canvas.innerHTML = `<div class="error-msg">Failed to load: ${err.message}</div>`;
                stepText.innerText = t('error_loading');
                console.error('Fetch error:', err);
            });
    }

    function applyCurrentMode(autoStartStep1) {
        updateCitations();

        if (currentParallelism === 'compare') {
            stepsData = [];
            currentStep = 0;
            btnPrev.disabled = true;
            btnNext.disabled = true;
            setCommMetricVisible(false);
            renderCompareDashboard();
            return;
        }

        if (currentParallelism === 'single') {
            stepsData = variantData.steps || [];
            setCommMetricVisible(false);
        } else {
            stepsData = (variantData.parallelisms && variantData.parallelisms[currentParallelism]) || [];
            setCommMetricVisible(true);
        }

        currentStep = 0;
        if (autoStartStep1 && stepsData.length > 0) {
            updateStep(0);
            currentStep = 1;
            btnPrev.disabled = false;
            btnNext.disabled = stepsData.length <= 1;
        } else {
            resetToInitial();
            btnPrev.disabled = true;
            btnNext.disabled = stepsData.length === 0;
        }
    }

    function setCommMetricVisible(show) {
        metCommBox.style.display = show ? 'flex' : 'none';
        metKvBox.classList.toggle('metric-box-last', !show);
    }

    function updateCitations() {
        if (!variantData) return;
        const baseCits = variantData.citations || [];
        let parCits = [];
        if (variantData.parallelism_citations) {
            if (currentParallelism === 'compare') {
                // Show 1 key paper per parallelism
                Object.values(variantData.parallelism_citations).forEach(list => {
                    if (list && list.length > 0) parCits.push(list[0]);
                });
            } else if (currentParallelism !== 'single' && variantData.parallelism_citations[currentParallelism]) {
                parCits = variantData.parallelism_citations[currentParallelism];
            }
        }
        renderCitations(baseCits, parCits);
    }

    function resetToInitial() {
        const meta = PARALLELISM_META[currentParallelism] || PARALLELISM_META.single;
        stepText.innerText = currentParallelism === 'single' ? t('arch_loaded') : `${meta.desc} Click Next or press →.`;
        stepTitle.innerText = currentParallelism === 'single' ? t('initialization') : meta.label;
        stepNum.innerText = "0";
        stepTotal.innerText = ` / ${stepsData.length}`;
        stepRationaleBlock.style.display = 'none';
        stepFormula.innerHTML = "$$\\text{Ready}$$";

        canvas.innerHTML = `<div class="waiting">${t('click_next')}</div>`;

        metStepMemVal.innerText = `0 ${t('elements')}`;
        metStepMemEq.innerHTML = "$$O(1)$$";
        metStepFlopsVal.innerText = `0 ${t('ops')}`;
        metStepFlopsEq.innerHTML = "$$O(1)$$";
        metStepKvVal.innerText = `0 ${t('elements')}`;
        metStepKvEq.innerHTML = "$$O(1)$$";
        metStepCommVal.innerText = "None";
        metStepCommEq.innerHTML = "$$O(0)$$";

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
        stepTitle.innerText = stepField(step, 'title');
        stepText.innerText = stepField(step, 'text');

        const rat = stepField(step, 'rationale');
        if (rat) {
            stepRationale.innerText = rat;
            stepRationaleBlock.style.display = 'block';
        } else {
            stepRationaleBlock.style.display = 'none';
        }

        stepFormula.innerHTML = step.formula;

        // Populate metrics
        const currM = step.metrics || {
            memory: { val: 0, eq: "O(1)" },
            compute: { val: 0, eq: "O(1)" },
            kv_cache: { val: 0, eq: "O(1)" },
        };

        const memValRaw = typeof currM.memory === 'object' ? currM.memory.val : currM.memory;
        const flopsValRaw = typeof currM.compute === 'object' ? currM.compute.val : currM.compute;
        const kvValRaw = typeof currM.kv_cache === 'object' ? currM.kv_cache.val : currM.kv_cache;

        metStepMemVal.innerText = typeof memValRaw === 'number' ? `${memValRaw} ${t('elements')}` : `${memValRaw}`;
        metStepFlopsVal.innerText = typeof flopsValRaw === 'number' ? `${flopsValRaw} ${t('ops')}` : `${flopsValRaw}`;
        metStepKvVal.innerText = typeof kvValRaw === 'number' ? `${kvValRaw} ${t('elements')}` : `${kvValRaw}`;

        metStepMemEq.innerHTML = typeof currM.memory === 'object' ? "$$" + currM.memory.eq + "$$" : "$$O(d)$$";
        metStepFlopsEq.innerHTML = typeof currM.compute === 'object' ? "$$" + currM.compute.eq + "$$" : "$$O(T \\cdot d^2)$$";
        metStepKvEq.innerHTML = typeof currM.kv_cache === 'object' ? "$$" + currM.kv_cache.eq + "$$" : "$$O(1)$$";

        if (currM.comm) {
            const c = currM.comm;
            if (typeof c.val === 'number') {
                metStepCommVal.innerText = c.val > 0 ? `${c.collective} (${c.val} el.)` : (c.collective || 'None');
            } else {
                metStepCommVal.innerText = c.collective || c.val;
            }
            metStepCommEq.innerHTML = "$$" + c.eq + "$$";
        }

        // Render matrix visualization or summary dashboard
        canvas.innerHTML = '';
        const visContainer = document.createElement('div');
        visContainer.className = 'vis-container';

        if (currM.memory && currM.memory.val === 'Peak') {
            visContainer.appendChild(createSummaryDashboard(currM));
        } else {
            // Separate any top banners from main flow elements
            const banners = (step.elements || []).filter(el => el.type === 'note_banner');
            const bodyEls = (step.elements || []).filter(el => el.type !== 'note_banner');

            if (banners.length > 0) {
                const stack = document.createElement('div');
                stack.className = 'vis-stack';
                banners.forEach(b => stack.appendChild(createBanner(b)));
                const row = document.createElement('div');
                row.className = 'vis-row';
                bodyEls.forEach(el => row.appendChild(renderElement(el)));
                stack.appendChild(row);
                visContainer.appendChild(stack);
            } else {
                bodyEls.forEach(el => visContainer.appendChild(renderElement(el)));
            }
        }

        canvas.appendChild(visContainer);
        typesetMath();
    }

    function createSummaryDashboard(currM) {
        const dashboard = document.createElement('div');
        dashboard.className = 'summary-dashboard';

        const memEq = currM.memory.eq;
        const flopsEq = currM.compute.eq;
        const kvEq = currM.kv_cache.eq;
        const isParallel = currentParallelism !== 'single';
        const prefix = isParallel ? 'Per-GPU ' : '';

        const getComplexityClass = (eq) => {
            if (eq.includes('T^2') || eq.includes('N^2')) return 'complexity-quadratic';
            if (eq.includes('T') || eq.includes('N') || eq.includes('d_k') || eq.includes('W')) return 'complexity-linear';
            return 'complexity-constant';
        };

        const getComplexityLabel = (eq) => {
            if (eq.includes('T^2') || eq.includes('N^2')) return currentLang === 'bn' ? 'কোয়াড্রেটিক (মন্থর)' : 'Quadratic';
            if (eq.includes('T') || eq.includes('N') || eq.includes('d_k') || eq.includes('W')) return currentLang === 'bn' ? 'লিনিয়ার / সাব-লিনিয়ার' : 'Linear / Sub-quadratic';
            return currentLang === 'bn' ? 'কনস্ট্যান্ট (খুব দ্রুত)' : 'Constant (Fast)';
        };

        let cardsHtml = `
            <div class="summary-card ${getComplexityClass(memEq)}">
                <div class="card-icon">🧠</div>
                <div class="card-title">${prefix}${t('step_mem')}</div>
                <div class="card-formula math">$$${memEq}$$</div>
                <div class="card-badge">${getComplexityLabel(memEq)}</div>
            </div>
            <div class="summary-card ${getComplexityClass(flopsEq)}">
                <div class="card-icon">⚡</div>
                <div class="card-title">${prefix}${t('step_flops')}</div>
                <div class="card-formula math">$$${flopsEq}$$</div>
                <div class="card-badge">${getComplexityLabel(flopsEq)}</div>
            </div>
            <div class="summary-card ${getComplexityClass(kvEq)}">
                <div class="card-icon">💾</div>
                <div class="card-title">${prefix}${t('step_cache')}</div>
                <div class="card-formula math">$$${kvEq}$$</div>
                <div class="card-badge">${getComplexityLabel(kvEq)}</div>
            </div>
        `;

        if (currM.comm) {
            const commEq = currM.comm.eq;
            const collective = currM.comm.collective || 'Collective';
            cardsHtml += `
                <div class="summary-card complexity-comm">
                    <div class="card-icon">🔀</div>
                    <div class="card-title">${t('step_comm')}</div>
                    <div class="card-formula math">$$${commEq}$$</div>
                    <div class="card-badge">${collective}</div>
                </div>
            `;
        }

        dashboard.innerHTML = cardsHtml;
        return dashboard;
    }

    function renderCompareDashboard() {
        const overview = (variantData && variantData.parallelism_overview) || [];
        const activeBtn = document.querySelector('.variants button.active');
        const variantLabel = activeBtn ? activeBtn.textContent.trim() : currentVariant;

        stepNum.innerText = "★";
        stepTotal.innerText = "";
        stepTitle.innerText = `${t('compare_title')}: ${variantLabel}`;
        stepText.innerText = t('compare_subtitle');
        stepRationaleBlock.style.display = 'block';
        stepRationale.innerText = "Real production clusters compose 3D–5D parallelisms (e.g., TP inside a node + CP/KVCP for long context + PP/EP across nodes + DP/FSDP across replicas).";
        stepFormula.innerHTML = "$$P_{\\text{total}} = TP \\times CP \\times KVCP \\times PP \\times EP \\times DP$$";

        metStepMemVal.innerText = "Compare";
        metStepMemEq.innerHTML = "$$\\text{Per-GPU}$$";
        metStepFlopsVal.innerText = "6 Modes";
        metStepFlopsEq.innerHTML = "$$\\text{TP..DP}$$";
        metStepKvVal.innerText = "Click Card";
        metStepKvEq.innerHTML = "$$\\text{Interactive}$$";

        canvas.innerHTML = '';
        const container = document.createElement('div');
        container.className = 'compare-dashboard';

        const header = document.createElement('div');
        header.className = 'compare-header';
        header.innerHTML = `
            <h3>${variantLabel} — Distributed Parallelism Matrix</h3>
            <p>${t('compare_subtitle')}</p>
        `;
        container.appendChild(header);

        const grid = document.createElement('div');
        grid.className = 'compare-grid';

        overview.forEach(item => {
            const card = document.createElement('div');
            card.className = `compare-card status-${item.status}`;
            card.setAttribute('role', 'button');
            card.setAttribute('tabindex', '0');

            card.innerHTML = `
                <div class="compare-card-top">
                    <span class="compare-short">${item.short}</span>
                    <span class="compare-status-badge badge-${item.status}">${item.status_label}</span>
                </div>
                <div class="compare-card-name">${item.name}</div>
                <div class="compare-meta-row">
                    <span class="compare-meta-key">${t('sharded_dim')}:</span>
                    <span class="compare-meta-val">${item.sharded_dim}</span>
                </div>
                <div class="compare-meta-row">
                    <span class="compare-meta-key">${t('per_gpu_kv')}:</span>
                    <span class="compare-meta-val math">\\(${item.kv_eq}\\)</span>
                </div>
                <div class="compare-meta-row">
                    <span class="compare-meta-key">${t('collective_comm')}:</span>
                    <span class="compare-meta-val compare-comm-text">${item.comm}</span>
                </div>
                <p class="compare-note">${item.note}</p>
                <div class="compare-cta">${t('compare_explore')}</div>
            `;

            const go = () => selectParallelism(item.id);
            card.addEventListener('click', go);
            card.addEventListener('keydown', (e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    go();
                }
            });
            grid.appendChild(card);
        });

        container.appendChild(grid);
        canvas.appendChild(container);
        typesetMath();
    }

    function typesetMath() {
        if (window.MathJax && MathJax.typesetPromise) {
            MathJax.typesetPromise().catch(err => console.warn('MathJax error:', err));
        }
    }

    function renderCitations(baseCitations, parCitations = []) {
        citationsList.innerHTML = '';
        const addEntries = (list, tag) => {
            list.forEach(c => {
                const entry = document.createElement('div');
                entry.className = 'citation-entry';
                const tagHtml = tag ? `<span class="citation-tag">${tag}</span> ` : '';
                entry.innerHTML = `${tagHtml}${c.authors} (${c.year}). <a href="${c.url}" target="_blank" rel="noopener">${c.title}</a>. <span class="citation-venue">${c.venue}</span>`;
                citationsList.appendChild(entry);
            });
        };
        addEntries(baseCitations, '');
        if (parCitations.length > 0) {
            const divider = document.createElement('div');
            divider.className = 'citation-divider';
            divider.textContent = currentParallelism === 'compare'
                ? 'Parallelism Papers'
                : `${PARALLELISM_META[currentParallelism]?.label || currentParallelism.toUpperCase()} Papers`;
            citationsList.appendChild(divider);
            addEntries(parCitations, currentParallelism === 'compare' ? '' : currentParallelism.toUpperCase());
        }
    }

    // --- GENERIC ELEMENT RENDERERS ---

    function renderElement(el) {
        if (el.type === 'matrix') {
            return createMatrix(el.data, el.label);
        }
        if (el.type === 'operator') {
            return createOperator(el.value);
        }
        if (el.type === 'gpu_group') {
            return createGpuGroup(el);
        }
        if (el.type === 'comm_badge') {
            return createCommBadge(el);
        }
        if (el.type === 'note_banner') {
            return createBanner(el);
        }
        if (el.type === 'pipeline_diagram') {
            return createPipelineDiagram(el);
        }
        return document.createElement('div');
    }

    function createGpuGroup(el) {
        const box = document.createElement('div');
        box.className = `gpu-group gpu-rank-${el.rank}`;

        const header = document.createElement('div');
        header.className = 'gpu-group-header';

        const titleSpan = document.createElement('span');
        titleSpan.className = 'gpu-group-title';
        titleSpan.textContent = el.title;
        header.appendChild(titleSpan);

        if (el.badge) {
            const badge = document.createElement('span');
            badge.className = `gpu-badge gpu-badge-${el.badge_style || 'neutral'}`;
            badge.textContent = el.badge;
            header.appendChild(badge);
        }

        box.appendChild(header);

        const body = document.createElement('div');
        body.className = 'gpu-group-body';
        (el.elements || []).forEach(child => {
            body.appendChild(renderElement(child));
        });
        box.appendChild(body);
        return box;
    }

    function createCommBadge(el) {
        const wrap = document.createElement('div');
        wrap.className = 'comm-badge';
        const arrow = el.direction === 'right' ? '━━▶' : '◀━━▶';
        wrap.innerHTML = `
            <div class="comm-arrow">${arrow}</div>
            <div class="comm-primitive">${el.primitive}</div>
            <div class="comm-detail">${el.detail}</div>
        `;
        return wrap;
    }

    function createBanner(el) {
        const banner = document.createElement('div');
        banner.className = `note-banner banner-${el.style || 'info'}`;
        const icon = el.style === 'warn' ? '⚠️' : (el.style === 'good' ? '✨' : 'ℹ️');
        banner.innerHTML = `<span class="banner-icon">${icon}</span><span>${el.text}</span>`;
        return banner;
    }

    function createPipelineDiagram(el) {
        const wrap = document.createElement('div');
        wrap.className = 'pipeline-diagram';

        const title = document.createElement('div');
        title.className = 'pipeline-title';
        title.textContent = 'Time Steps →';
        wrap.appendChild(title);

        (el.stages || []).forEach(stage => {
            const row = document.createElement('div');
            row.className = 'pipeline-row';

            const label = document.createElement('div');
            label.className = `pipeline-stage-label rank-${stage.rank}`;
            label.textContent = stage.label;
            row.appendChild(label);

            const slots = document.createElement('div');
            slots.className = 'pipeline-slots';
            stage.slots.forEach(s => {
                const cell = document.createElement('div');
                cell.className = `pipe-slot pipe-${s.type}`;
                cell.textContent = s.text;
                slots.appendChild(cell);
            });
            row.appendChild(slots);
            wrap.appendChild(row);
        });

        if (el.bubble_note) {
            const note = document.createElement('div');
            note.className = 'pipeline-bubble-note';
            note.textContent = el.bubble_note;
            wrap.appendChild(note);
        }

        return wrap;
    }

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
