async function main() {
    const listRes = await fetch('http://127.0.0.1:9222/json/list');
    const tabs = await listRes.json();
    console.log(`Total tabs: ${tabs.length}`);
    
    for (const tab of tabs) {
        if (tab.url.includes('bybit.com')) {
            console.log(`\nChecking Bybit tab: [${tab.title}] -> ${tab.url}`);
            try {
                const res = await new Promise((resolve, reject) => {
                    const ws = new WebSocket(tab.webSocketDebuggerUrl);
                    const timeout = setTimeout(() => { ws.close(); resolve('Timeout'); }, 3000);
                    ws.onopen = () => {
                        ws.send(JSON.stringify({
                            id: 1,
                            method: 'Runtime.evaluate',
                            params: {
                                expression: `(() => {
                                    const text = document.body ? document.body.innerText : '';
                                    return JSON.stringify({
                                        url: window.location.href,
                                        title: document.title,
                                        hasLogin: text.includes('Please Log In') || text.includes('Sign Up\\n\\nLog In'),
                                        hasDemo: text.includes('Demo Trading') || text.includes('Demo'),
                                        first500: text.slice(0, 500)
                                    });
                                })()`
                            }
                        }));
                    };
                    ws.onmessage = (msg) => {
                        clearTimeout(timeout);
                        const d = JSON.parse(msg.data);
                        ws.close();
                        resolve(d.result?.result?.value ? JSON.parse(d.result.result.value) : d);
                    };
                    ws.onerror = (err) => { clearTimeout(timeout); resolve(err.message); };
                });
                console.log('Result:', res);
            } catch (e) {
                console.log('Error:', e.message);
            }
        }
    }
}
main();
