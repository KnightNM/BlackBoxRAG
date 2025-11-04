module.exports = {
  style: {
    postcss: {
      plugins: [
        require('@tailwindcss/postcss'), // Use the correct plugin name
        require('autoprefixer'),
      ],
    },
  },
};