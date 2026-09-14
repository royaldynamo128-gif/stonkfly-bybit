const ws = new WebSocket('ws://127.0.0.1:9222/devtools/page/E3B0A0BEF8F83A51E79307785DF45A03');

ws.onopen = () => {
    ws.send(JSON.stringify({
        id: 1,
        method: 'Runtime.evaluate',
        params: {
            expression: `(() => {
                const bodyText = document.body.innerText;
                const isLoggedIn = !bodyText.includes("Please Log In or Sign Up first") && !bodyText.includes("Sign Up\\n\\nLog In");
                const isDemo = bodyText.includes("Demo Trading");
                return JSON.stringify({
                    url: window.location.href,
                    title: document.title,
                    isLoggedIn,
                    isDemo,
                    sample: bodyText.slice(0, 300)
                });
            })()`
        }
    }));
};

ws.onmessage = (msg) => {
    const data = JSON.parse(msg.data);
    if (data.result && data.result.result) {
        console.log('Result:', JSON.parse(data.result.result.value));
    } else {
        console.log('Raw message:', data);
    }
    ws.close();
};

ws.onerror = (err) => {
    console.error('WS Error:', err);
};
