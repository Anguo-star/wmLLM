"""Check the standalone LLM plan; requires Playwright and a Chromium install."""
import base64
import hashlib
import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'docs/assets/archive/nanoastra_fineart_semantic_world_model_roadmap.html'


def run():
    with sync_playwright() as p:
        options = {'headless': True}
        if os.environ.get('WM_CHROMIUM_EXECUTABLE'):
            options['executable_path'] = os.environ['WM_CHROMIUM_EXECUTABLE']
        browser = p.chromium.launch(**options)
        page = browser.new_page(viewport={'width': 1440, 'height': 1000}, reduced_motion='reduce')
        errors, requests = [], []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('request', lambda request: requests.append(request.url))
        page.goto(PLAN.as_uri())
        page.wait_for_function('document.querySelector("#blueprint img").naturalWidth > 0')
        assert 'LLM 统一操控' in page.title()
        assert page.locator('#sidenav a').count() == 5
        assert page.locator('main > section').count() == 5
        assert page.locator('#experiments, #runtime, #platform').count() == 0
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        assert page.locator('#blueprint img').get_attribute('src').startswith('data:image/')
        assert page.locator('a[href="world_model_predictor_survey.html"]').count() >= 1
        page.screenshot(path='/tmp/wm-llm-plan-desktop.png')

        page.locator('#sidenav a[href="#datasets"]').click()
        page.locator('#wm-source-search').fill('Honey')
        assert page.locator('#wm-source-table tbody tr:visible').count() == 1
        assert page.locator('#wm-source-count').inner_text() == '1 / 6 项'
        page.locator('#wm-source-search').fill('not-a-dataset')
        assert page.locator('#wm-source-table tbody tr:visible').count() == 0
        page.locator('#wm-source-search').fill('')
        assert page.locator('#wm-source-table tbody tr:visible').count() == 6
        assert page.locator('#datasets a[href="https://huggingface.co/datasets/tencent/Hy-Embodied-0.5-VLA-Data"]').count() >= 1

        fixture = json.loads((ROOT / 'examples/fineart/fast/joint_delta_trial_v0.json').read_text())
        frames = page.locator('.camera-grid img')
        assert frames.count() == 4
        page.wait_for_function('Array.from(document.querySelectorAll(".camera-grid img")).every(img => img.naturalWidth === 640 && img.naturalHeight === 360)')
        for i, expected in enumerate(fixture['student_input']['images']):
            assert frames.nth(i).get_attribute('data-camera') == expected['camera']
            src = frames.nth(i).get_attribute('src')
            assert src.startswith('data:image/jpeg;base64,')
            assert hashlib.sha256(base64.b64decode(src.split(',', 1)[1])).hexdigest() == expected['sha256']
        page.locator('.camera-grid').screenshot(path='/tmp/wm-llm-plan-real-frames.png')
        page.locator('.frame-open').first.click()
        assert page.locator('#frame-viewer').evaluate('(el) => el.open')
        assert page.locator('#frame-viewer img').get_attribute('src') == frames.first.get_attribute('src')
        page.keyboard.press('Escape')
        assert not page.locator('#frame-viewer').evaluate('(el) => el.open')

        page.evaluate('location.hash = "sample-source"')
        page.wait_for_function('document.getElementById("sample-source").open')
        assert '8365' in page.locator('#sample-source').inner_text()
        assert page.locator('#sample-processing-table tbody tr').count() == 6
        assert 'move x -29.4' in page.locator('#sample-conversion').inner_text()
        assert '<IMAGE_4>' in page.locator('#examples').inner_text()
        assert '<think></think>' in page.locator('#examples').inner_text()
        response = json.loads(page.locator('#sample-output').inner_text().split('</think>', 1)[1])
        assert response['progress'] == fixture['assistant_target']['progress']
        v3 = json.loads((ROOT / 'examples/fineart/fast/ee_delta_training_row_v3.jsonl').read_text())
        assert response == json.loads(v3['messages'][-1]['content'])
        assert len(response['steps']) == 3
        assert 'grip +0.01' in response['steps'][1]['right']
        assert 'grip +0.02' in response['steps'][2]['right']
        assert 'step_ticks: [2, 2, 2]' in page.locator('#sample-input').inner_text()
        slow = page.locator('#slow-output').inner_text()
        assert len(slow.split('</think>', 1)[0].removeprefix('<think>').strip()) > 0
        assert json.loads(slow.split('</think>', 1)[1]) == response
        assert '不作为训练标签' in page.locator('#slow-example').inner_text()
        evidence = [json.loads(line) for line in
                    (ROOT / 'docs/assets/experiments/fineart_step_evidence.jsonl').read_text().splitlines()]
        assert len(evidence) == 3
        page.locator('#step-evidence summary').click()
        page.wait_for_function('Array.from(document.querySelectorAll("#step-evidence img")).every(img => img.naturalWidth === 640)')
        page.locator('#step-evidence .frame-open').first.click()
        assert page.locator('#frame-viewer').evaluate('(el) => el.open')
        page.keyboard.press('Escape')
        page.locator('#step-evidence summary').click()
        assert page.locator('#step-evidence img').count() == 12
        for record in evidence:
            assert record['after']['frame_index'] == record['action_frame_range_inclusive'][1] + 1
            for view in record['after']['images']:
                src = page.locator('#' + view['html_image_id']).get_attribute('src')
                assert hashlib.sha256(base64.b64decode(src.split(',', 1)[1])).hexdigest() == view['sha256']
        think = json.loads(slow.split('</think>', 1)[0].removeprefix('<think>').strip())
        assert set(think) == {'state', 'forecast', 'check'}
        assert [entry['step_index'] for entry in think['forecast']] == [0, 1, 2]
        page.locator('#sample-source summary').click()

        page.locator('#wm-source-search').fill('Honey')
        page.evaluate('window.dispatchEvent(new Event("beforeprint"))')
        assert page.locator('details:not([open])').count() == 0
        assert page.locator('#wm-source-table tbody tr[hidden]').count() == 0
        page.evaluate('window.dispatchEvent(new Event("afterprint"))')
        assert page.locator('#wm-source-table tbody tr[hidden]').count() == 5
        assert not page.locator('#sample-source').evaluate('(el) => el.open')
        assert not page.locator('#raw-sample-fields').evaluate('(el) => el.open')
        page.locator('#wm-source-search').fill('')

        page.set_viewport_size({'width': 390, 'height': 844})
        for section in ['overview', 'design', 'datasets', 'data-plan', 'examples']:
            page.evaluate('(id) => { location.hash = id; }', section)
            page.wait_for_timeout(100)
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), section
        page.evaluate('location.hash = "datasets"')
        page.wait_for_timeout(150)
        page.screenshot(path='/tmp/wm-llm-plan-mobile.png')
        page.evaluate('location.hash = "overview"')
        page.wait_for_timeout(150)
        page.screenshot(path='/tmp/wm-llm-plan-mobile-overview.png')
        page.evaluate('location.hash = "examples"')
        page.screenshot(path='/tmp/wm-llm-plan-mobile-example.png')
        page.locator('.camera-grid .frame-open').last.click()
        assert page.locator('#frame-viewer').evaluate('(el) => el.open')
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        page.screenshot(path='/tmp/wm-llm-plan-mobile-zoom.png')
        page.locator('#frame-close').click()

        no_js = browser.new_page(java_script_enabled=False, viewport={'width': 390, 'height': 844})
        no_js.goto(PLAN.as_uri())
        assert no_js.locator('#wm-source-table tbody tr').count() == 6
        assert no_js.evaluate('document.documentElement.scrollWidth <= innerWidth')
        assert no_js.locator('.camera-grid img').count() == 4
        no_js.locator('#raw-sample-fields summary').click()
        assert no_js.locator('#raw-sample-fields').evaluate('(el) => el.open')
        assert not errors, errors
        assert not any(url.startswith(('https://', 'http://')) for url in requests), requests
        browser.close()
        print('LLM plan passed: five sections, six-source filtering, four exact source frames and zoom, real example/conversion, print state, desktop/mobile and no-JS.')


if __name__ == '__main__':
    run()
