module.exports = function override(config) {
    // Modify Webpack config to ignore AntD source map warnings
    config.module.rules = config.module.rules.map(rule => {
      if (rule.oneOf) {
        rule.oneOf.forEach(loader => {
          if (loader.loader && loader.loader.includes('source-map-loader')) {
            loader.options = {
              filterSourceMappingUrl: (url) => url.startsWith('webpack://antd/') ? 'remove' : 'parse'
            };
          }
        });
      }
      return rule;
    });
    return config;
  };